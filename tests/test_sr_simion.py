from dataclasses import replace
import re
import sys

import numpy as np
import pytest

from msdesign.adapters.simion import prepare_command
from msdesign.adapters.simion.single_reflection import project_sr
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import coaxial_example
from msdesign.tracing.axial_exact import trace_axial
from research.oa_single_reflection_tof.run import demonstration


@pytest.fixture(scope="module")
def projection():
    return project_sr(coaxial_example())


def test_gem_represents_the_assembled_electrodes_and_open_bores(projection):
    p = projection
    assert p.nodes.shape == (137, 137, 484)
    assert p.origin_m == pytest.approx((-.034, -.034, -.007))
    marker, header, *fills = p.gem.splitlines()
    assert marker == "; MSDesign SR geometry only: oa/intermediate_grid_2"
    assert header == "pa_define(137,137,484,planar,none,electrostatic,,0.5,unit=gu,surface=none)"
    nodes = np.zeros_like(p.nodes)
    for fill in fills:
        group, rect = re.fullmatch(r"e\((\d+)\) \{ fill \{ within \{ box3d\(([0-9,]+)\) \} \} \}", fill).groups()
        coords = list(map(int, rect.split(",")))
        block = nodes[tuple(slice(lo, hi+1) for lo,hi in zip(coords[:3], coords[3:], strict=True))]
        assert not block.any()
        block.fill(int(group))
    np.testing.assert_array_equal(nodes, p.nodes)

    def label(point):
        i = np.rint((np.asarray(point)-p.origin_m)/p.pitch_m).astype(int)
        return nodes[tuple(i)]

    assert label((0, 0, -.0005)) == p.groups["oa", "repeller"]
    assert label((0, 0, .0055)) == 0
    assert label((.005, 0, .0055)) == p.groups["oa", "intermediate_grid_1"]
    assert label((0, 0, .01)) == 0
    assert label((0, 0, .145)) == 0
    assert label((.017, 0, .145)) == p.groups["tof", "reflectron_stage1_ring_1"]
    assert label((.010, 0, .019)) == p.groups["tof", "common_ground"]
    assert label((.010, 0, .0185)) == 0
    assert label((.010, 0, .0205)) == 0
    assert p.open_bores["oa", "ring1"] == 2
    for ring in range(1, 4):
        assert p.open_bores["tof", f"reflectron_stage1_ring_{ring}"] == 3
    assert p.node_counts["tof", "detector"] == 591
    detector, = [plane for plane in p.planes if plane.name == "detector"]
    assert (detector.instance, detector.z_m, detector.center_m, detector.radius_m) == (
        "tof", .02, (.01, 0.), .004)
    assert set(p.ideal_groups) == {("oa", "intermediate_grid_2"), ("oa", "exit_grid"),
                                  ("tof", "reflectron_entry_grid")}


def test_absolute_pulse_edges_and_native_prepare_input(projection, tmp_path):
    p = projection
    pulse, = p.pulses
    assert (pulse.start_s, pulse.stop_s) == (2e-6, 12e-6)
    repeller = p.groups["oa", "repeller"]
    ring = p.groups["oa", "intermediate_grid_1"]
    back = p.groups["tof", "reflectron_backplate"]
    _, source = demonstration()
    for elapsed in pulse.start_s - source.time_s:
        for birth in source.time_s:
            time = birth + elapsed
            expected = 1 if pulse.start_s <= time < pulse.stop_s else 0
            volts = p.voltages_at(time)
            assert (volts[repeller], volts[ring], volts[back]) == (100*expected, 70*expected, 200)
    assert p.voltages_at(np.nextafter(pulse.start_s, -np.inf))[repeller] == 0
    assert p.voltages_at(pulse.start_s)[repeller] == 100
    assert p.voltages_at(np.nextafter(pulse.stop_s, -np.inf))[repeller] == 100
    assert p.voltages_at(pulse.stop_s)[repeller] == 0
    for gem in (p, p.gem):
        with pytest.raises(ValueError, match="oa/intermediate_grid_2"):
            prepare_command(sys.executable, tmp_path, gem, electrode_voltages=pulse.voltages_v)
    assert not list(tmp_path.iterdir())


def test_two_electrodes_in_different_groups_cannot_share_nodes():
    instrument = coaxial_example()
    (oa_name, oa, oa_pose), (tof_name, tof, tof_pose) = instrument.instances
    repeller = oa.electrodes[0]
    detector = replace(repeller, name="detector", group="common_ground")
    small = replace(instrument, instances=(
        (oa_name, replace(oa, electrodes=(repeller,)), oa_pose),
        (tof_name, replace(tof, electrodes=(detector,)), tof_pose),
    ))
    with pytest.raises(ValueError, match="tof/detector shares nodes"):
        project_sr(small, pitch_m=.001)


def test_changed_grid_voltage_and_pitch(projection):
    instrument, source = demonstration(potentials_v=(100., 70., 70., 0.))
    changed = project_sr(instrument)
    assert changed.gem == projection.gem
    assert changed.baseline_v == projection.baseline_v
    assert changed.pulses == projection.pulses
    with pytest.raises(ValueError, match="oa/intermediate_grid_2"):
        changed.require_field_support()

    def first_arrival(case):
        obs = case.trace(source, tracer=trace_axial, stop_s=60e-6).observation
        return obs.select(plane="detector", direction=-1).time_s[0]

    assert first_arrival(instrument) != pytest.approx(first_arrival(coaxial_example()), abs=1e-9)
    with pytest.raises(MemoryError, match="17661564 nodes"):
        project_sr(instrument, pitch_m=.0004, max_memory_bytes=1000)
