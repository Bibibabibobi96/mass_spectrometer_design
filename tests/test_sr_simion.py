import json
import re
import sys

import numpy as np
import pytest

from msdesign.adapters.simion import prepare_command
from msdesign.adapters.simion.grid import project_grid
from msdesign.assemblies.designs.coaxial_oa_tof import coaxial_example
from msdesign.tracing import trace_axial
from research.oa_time_focus.run import demonstration


def project(instrument, **options):
    return project_grid(instrument.design.layout.electrode_geometry, drives=instrument.drives,
                        required_bores=instrument.design.required_bores, **options)


@pytest.fixture(scope="module")
def projection():
    return project(coaxial_example())


def test_gem_represents_the_assembled_electrodes_and_open_bores(projection):
    p = projection
    assert p.nodes.shape == (137, 137, 483)
    # From -7 to 234 mm inclusive. A genuine extension must still add a node.
    with pytest.raises(MemoryError, match=r"137, 137, 484"):
        project(coaxial_example(drift_m=.1+1e-10), max_memory_bytes=1000)
    assert p.origin_m == pytest.approx((-.034, -.034, -.007))
    marker, header, *fills, owners = p.gem.splitlines()
    layout = coaxial_example().design.layout.electrode_geometry
    owners = json.loads(owners.removeprefix("; msdesign owners "))
    assert [(label, instance, body, kind) for label, instance, body, kind, *_ in owners] == [
                (p.groups[key, e.group], key, e.body.name, "electrode") for key, e in layout.members]
    assert marker == "; MSDesign geometry only: oa/intermediate_grid_2, oa/exit_grid, mirror/entry_grid"
    assert header == "pa_define(137,137,483,planar,none,electrostatic,,0.5,unit=gu,surface=none)"
    nodes = np.zeros_like(p.nodes)
    for fill in fills:
        group, rect = re.fullmatch(r"e\((\d+)\) \{ fill \{ within \{ box3d\(([0-9,]+)\) \} \} \}", fill).groups()
        coords = list(map(int, rect.split(",")))
        block = nodes[tuple(slice(lo, hi+1) for lo,hi in zip(coords[:3], coords[3:], strict=True))]
        assert not block.any()
        block.fill(int(group))
    np.testing.assert_array_equal(nodes, p.nodes)

    # The hollow wall, rear cap and detector share ground and intersecting envelopes.
    from msdesign.adapters.simion.terminal import _ContactGrid
    contacts = _ContactGrid(dict(owners=owners, origin_m=p.origin_m),
                            dict(shape=nodes.shape, pitch_mm=np.multiply(p.pitch_m, 1000)))
    contacts.maximum = 100.
    contacts.nodes = nodes.copy()
    contacts.nodes[contacts.nodes != 0] += 200
    for point, expected in (((-.00958, 0., -.004), ("tube", "rear_cap")),
                            ((.030, 0., .175), ("tube", "wall")), ((.010, 0., .020), ("detector", "plate"))):
        assert contacts.contact(0., point).target == expected
    assert contacts.contact(0., (.030, 0., -.004)).target is None

    def label(point):
        i = np.rint((np.asarray(point)-p.origin_m)/p.pitch_m).astype(int)
        return nodes[tuple(i)]

    assert label((0, 0, -.0005)) == p.groups["oa", "repeller"]
    assert label((0, 0, .0055)) == 0
    assert label((.005, 0, .0055)) == p.groups["oa", "intermediate_grid_1"]
    assert label((0, 0, .01)) == 0
    assert label((0, 0, .145)) == 0
    assert label((.017, 0, .145)) == p.groups["mirror", "stage1_ring_1"]
    assert label((.010, 0, .019)) == p.groups["detector", "collector"]
    assert label((.010, 0, .0185)) == 0
    assert label((.010, 0, .0205)) == 0
    assert p.open_bores["oa", "ring1"] == 2
    for ring in range(1, 4):
        assert p.open_bores["mirror", f"stage1_ring_{ring}"] == 3
    assert p.node_counts["detector", "plate"] == 591
    detector, = [plane for plane in coaxial_example().design.planes if plane.name == "incident"]
    assert (detector.instance, detector.center_m, detector.radius_m) == (
        "detector", (.01, 0., .02), .004)
    assert set(p.unsupported_groups) == {("oa", "intermediate_grid_2"), ("oa", "exit_grid"),
                                  ("mirror", "entry_grid")}


def test_absolute_pulse_edges_and_native_prepare_input(projection, tmp_path):
    p = projection
    _, windows = p.drives.rectangular_basis()
    (start, stop), = windows
    assert (start, stop) == (2e-6, 12e-6)
    repeller = "oa", "repeller"
    ring = "oa", "intermediate_grid_1"
    back = "mirror", "backplate"
    _, source = demonstration()
    for elapsed in start - source.time_s:
        for birth in source.time_s:
            time = birth + elapsed
            expected = 1 if start <= time < stop else 0
            volts = p.drives.voltages_v(time)
            assert (volts[repeller], volts[ring], volts[back]) == (100*expected, 70*expected, 200)
    assert p.drives.voltages_v(np.nextafter(start, -np.inf))[repeller] == 0
    assert p.drives.voltages_v(np.float32(start))[repeller] == 0
    assert p.drives.voltages_v(start)[repeller] == 100
    with pytest.raises(ValueError):
        p.drives.voltages_v(True)
    assert p.drives.voltages_v(np.nextafter(stop, -np.inf))[repeller] == 100
    assert p.drives.voltages_v(stop)[repeller] == 0
    for gem in (p, p.gem):
        with pytest.raises(ValueError, match="oa/intermediate_grid_2"):
            prepare_command(sys.executable, tmp_path, gem, electrode_voltages=windows[start, stop])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("volts", [0., 30.])
def test_explicit_ideal_grids_include_ground_and_shared_metal_group(volts, tmp_path):
    from research.oa_time_focus.run import run_case
    instrument, _, _, p = run_case(potentials_v=(100.,70.,volts,0.), pitch_m=(.0005,.0005,.00025))
    grids = instrument.design.ideal_grids
    p.require_field_support()
    assert len(p.grid_counts) == 4 and not p.unsupported_groups
    baseline, _ = p.drives.rectangular_basis()
    missing = baseline.copy()
    del missing["oa", "exit_grid"]
    with pytest.raises(ValueError, match="(?i)zero volts"):
        prepare_command(sys.executable, tmp_path, p, electrode_voltages=missing)
    assert not list(tmp_path.iterdir())
    prepare_command(sys.executable, tmp_path, p, electrode_voltages=baseline)
    assert (tmp_path/"geometry.gem").read_text() == p.gem
    assert "0.5,0.5,0.25,unit=gu,surface=none" in p.gem
    for grid in grids:
        plane = grid.plane
        center = np.rint(np.subtract(plane.center_m, p.origin_m)/p.pitch_m).astype(int)
        assert p.grid_counts[plane.key] > 0
        assert p.nodes[tuple(center)] == p.groups[plane.instance, grid.group]
        assert not p.nodes[tuple(center+[0,0,1])] and not p.nodes[tuple(center-[0,0,1])]
    with pytest.raises(ValueError, match="(?i)single grid layer"):
        project(instrument, ideal_grids=grids, pitch_m=.0006)


def test_native_geometry_readback_rejects_lost_groups_and_wrong_ids(tmp_path):
    import struct
    import sys
    from msdesign.adapters.simion.grid import geometry_request, verify_geometry
    from msdesign.store.assets import Inputs
    header = "pa_define(3,3,3,planar,none,electrostatic,,0.5,0.5,0.25,surface=fractional)"
    groups = {("a","first"):1, ("b","first"):2}
    path = tmp_path/"geometry.pa#"
    data = np.zeros((3,3,3), dtype="<f8")
    data[0,0,0] = 200001
    def write(label):
        data[1,2,2] = 200000 + label
        path.write_bytes(struct.pack("<iidiiiiddd", -2,1,100000,3,3,3,1600,.5,.5,.25)+data.tobytes())
    request = geometry_request(Inputs(), (header, groups), executable=sys.executable)
    assert request.kind == "prepare"
    assert request.prepare(tmp_path)[1:6] == ["--quiet", "--nogui", "--noprompt", "--num-threads=1", "gem2pa"]
    write(2)
    assert request.collect(tmp_path).products == ("geometry.gem", "geometry.pa#")
    surface = tmp_path/"geometry.pa-surf"
    surface.touch()
    with pytest.raises(ValueError, match="(?i)fractional"):
        request.collect(tmp_path)
    surface.write_bytes(b"fixture")
    assert surface.name in request.collect(tmp_path).products
    assert verify_geometry(path, (header,groups)) == dict.fromkeys(groups,1)
    write(1)
    with pytest.raises(ValueError, match="(?i)Missing"):
        verify_geometry(path, (header,groups))
    write(3)
    with pytest.raises(ValueError, match="(?i)unmapped"):
        verify_geometry(path, (header,groups))

    from msdesign.adapters.desktop import file_stamp
    from msdesign.adapters.simion.geometry import GemProjection
    from msdesign.adapters.simion.requests import basis_request
    mesh = tmp_path/"part.stl"
    mesh.write_bytes(b"original")
    projection = GemProjection(header, groups, ((mesh, tuple(file_stamp(mesh))),))
    thin = GemProjection("; MSDesign geometry only: thin wire\n"+header, groups, projection.files)
    convert = geometry_request(Inputs(), thin, executable=sys.executable)
    with pytest.raises(ValueError, match="thin wire"):
        basis_request(Inputs(), thin, dict.fromkeys(groups, 0.), 1e-7, executable=sys.executable, namespace="test")
    refine, _ = basis_request(Inputs(), projection, dict.fromkeys(groups, 0.), 1e-7,
                              executable=sys.executable, namespace="test")
    from msdesign.geometry.electrodes import physical_name
    outputs = refine.collect(tmp_path).outputs
    assert {m: files[-1] for k, m, files in outputs if k == "response"} == {
        physical_name(key): f"field.pa{i}" for key, i in groups.items()}
    assert outputs[-1][-1][-1] == "field.pa0"
    mesh.write_bytes(b"changed")
    for op in (convert, refine):
        with pytest.raises(ValueError, match="(?i)changed"):
            op.check_inputs()


def test_two_electrodes_in_different_groups_cannot_share_nodes():
    overlapping = coaxial_example(detector_z_m=0., detector_center_m=(0., 0.))
    with pytest.raises(ValueError, match="detector/plate shares nodes"):
        project(overlapping, pitch_m=.001)


def test_changed_grid_voltage_and_pitch(projection):
    grounded = project(coaxial_example(potentials_v=(100., 70., 0., 0.)))
    with pytest.raises(ValueError, match="oa/exit_grid"):
        grounded.require_field_support()
    instrument, source = demonstration(potentials_v=(100., 70., 70., 0.))
    changed = project(instrument)
    assert changed.gem == projection.gem
    # The unprojected grid still has distinct scientific conditions.
    assert changed.drives != projection.drives
    for time in (0., 4e-6):
        actual, expected = (p.drives.voltages_v(time) for p in (changed, projection))
        for key in projection.groups:
            assert actual[key] == expected[key]
    with pytest.raises(ValueError, match="oa/intermediate_grid_2"):
        changed.require_field_support()

    def first_arrival(case):
        obs = trace_axial(source, stop_s=60e-6, **case.axial_inputs()).observation
        return obs.select(plane=("detector", "incident"), direction=-1).time_s[0]

    assert first_arrival(instrument) != pytest.approx(first_arrival(coaxial_example()), abs=1e-9)
    with pytest.raises(MemoryError, match="17661564 nodes"):
        project(instrument, pitch_m=.0004, max_memory_bytes=1000)
