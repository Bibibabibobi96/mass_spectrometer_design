from dataclasses import replace
from math import pi, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from msdesign import particles, physics, tracing
from msdesign.analysis.beam.passage import transmission
from msdesign.components.multipole import round_rods
from msdesign.fields.multipole import MultipoleField
from msdesign.fields.drive import PulseDrive, RFDrive, StaticDrive, SumDrive
from msdesign.fields.wiring import DriveTable
from msdesign.fields.electric import UniformField
from msdesign.fields.query import Region, measure, measure_blocks, sample_regions
from msdesign.fields.samples import FieldSample, FieldStatus
from msdesign.fields.coverage import Coverage, FieldWindow
from msdesign.geometry.extent import Extent
from msdesign.fields.response import GridDomain, ResponseBasis
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.tracing.boundaries import Limit, PotentialStep, Wall
from msdesign.tracing.terminal import BoundaryKind, Loss, StopReason


def test_static_map_rotates_positions_and_vectors_without_filling_gaps(tmp_path):
    from msdesign.store.codecs.grids import iter_grid_regions, read_grid, write_grid

    pose = Placement([[0,-1,0],[1,0,0],[0,0,1]], (.02,-.01,0))
    axes = ([0.,.002,.005], [-.001,.001], [0.,.01])
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    values = np.zeros_like(xyz)
    values[..., 1] = -1.-1000*xyz[..., 0]
    points = xyz.reshape(-1, 3)
    magnet = GridDomain.from_samples("measured", axes, points, magnetic_t=values.reshape(-1, 3), placement=pose)
    with pytest.raises(ValueError, match="(?i)order"):
        GridDomain.from_samples("scrambled", axes, points[::-1], electric_v_m=points)
    with pytest.raises(ValueError, match="(?i)complete"):
        GridDomain.from_samples("missing", axes, points[:-1], electric_v_m=points[:-1])
    p = pose.position((.0005,0,.005))
    sample = magnet.sample(p, 0)
    assert sample.electric_v_m is None and sample.magnetic_t == pytest.approx((1.5,0,0))
    assert magnet.sample(pose.position((.006,0,0)), 0).status is FieldStatus.OUTSIDE
    values[1, 0, 0, 1] = np.nan
    gap = replace(magnet, magnetic_t=values)
    assert gap.sample(p, 0).status is FieldStatus.MISSING
    assert magnet.sample(p, 0).status is FieldStatus.VALID
    q = pose.position((.003, .001, .01))
    reading = measure(gap, [p, q], 0., quantity="magnetic_t", condition="installed")
    assert list(reading.status) == ["missing", "valid"]
    np.testing.assert_array_equal(reading.values[1], magnet.sample(q, 0).magnetic_t)
    with pytest.raises(ValueError):
        ResponseBasis((magnet,))
    electric = GridDomain.from_samples("static", axes, points, electric_v_m=points, placement=pose, problem="plates:1")
    assert electric.sample(p, 0).electric_v_m == pytest.approx((0,.0005,.005))
    for domain, quantity, layout in ((gap, "magnetic_t", "blocks"), (electric, "fixed_v_m", "contiguous")):
        path = tmp_path / f"{quantity}.h5"
        binding = dict(frame="assembly", basis="measured:7")
        write_grid(path, domain, layout=layout, **binding)
        local = read_grid(path, quantity=quantity, region=np.s_[:2, :, :], **binding)
        assert local.problem == domain.problem
        assert local.placement == pose and local.sample(p, 0).status == domain.sample(p, 0).status
        np.testing.assert_equal(getattr(local, quantity), getattr(domain, quantity)[:2])
        for box, part in zip((slice(1, 3), slice(0, 2)), iter_grid_regions(
                path, quantity=quantity, regions=[np.s_[1:, :, :], np.s_[:2, :, :]], **binding), strict=True):
            np.testing.assert_equal(getattr(part, quantity), getattr(domain, quantity)[box])
        with pytest.raises(ValueError, match="(?i)in-domain"):
            read_grid(path, quantity=quantity, region=np.s_[:4, :, :], **binding)
        with pytest.raises(ValueError, match="(?i)source"):
            read_grid(path, quantity=quantity, frame="assembly", basis="other")
    import h5py
    with h5py.File(path, "r+") as data:
        grid = data[quantity]
        shape = grid["x"].shape
        layout = h5py.VirtualLayout(shape=shape, dtype="f8")
        layout[:] = h5py.VirtualSource("missing.h5", "x", shape=shape)
        del grid["x"]
        grid.create_virtual_dataset("x", layout, fillvalue=0.)
    with pytest.raises(ValueError, match="self-contained"):
        read_grid(path, quantity=quantity, **binding)


def test_paired_tiles_keep_nodes_clock_order_and_small_residuals():
    a, b, c = (("lens", k) for k in "abc")
    one = np.ones((2, 2, 2, 3))
    gap = one.copy()
    gap[1, 0, 0] = np.nan
    grid = GridDomain("joint", ([0., 1.],)*3, 1e16*one, {a: one, b: -1e16*one, c: gap},
                      reference_v={a: 1., b: 0., c: -2.})
    drives = DriveTable({a: StaticDrive(2.), b: StaticDrive(1.), c: PulseDrive(3., 1., 2., -2.)})
    field = ResponseBasis((grid,)).driven_by(drives)
    p = np.array([[0., 0., 0.], [1., 0., 0.], [.5, 0., 0.], [2., 0., 0.]])
    p = np.tile(p, (2, 1, 1))[:, ::-1]
    t = np.array([[1., 1., 2., 1.], [1., 2., 1., 2.]])
    options = dict(condition="pulse", quantity="electric_v_m")
    full = measure(field, p, t, **options)
    np.testing.assert_equal(full.values[..., 0], [[np.nan, np.nan, 1., 4.], [np.nan, 1., np.nan, 1.]])
    singles = [field.sample(q, s) for q, s in zip(p.reshape(-1, 3), t.flat)]
    assert list(full.status.flat) == [x.status for x in singles]
    for size in (1, 3, 4, 8):
        pieces = list(measure_blocks(field, p, t, block_size=size, max_work_bytes=4096, **options))
        assert all(x.valid.size <= size for x in pieces)
        assert len(pieces) > 1
        for key in ("positions_m", "time_s", "status", "values"):
            values = np.concatenate([getattr(x, key).ravel() for x in pieces])
            np.testing.assert_array_equal(values, getattr(full, key).ravel())
    with pytest.raises(ValueError):
        measure(field, p, t[0], **options)
    with pytest.raises(ValueError):
        next(measure_blocks(field, p, t, max_work_bytes=1, **options))


def test_batch_failure_does_not_retry_or_reassign_the_region():
    from types import SimpleNamespace
    def fail(points, times, quantity):
        raise ArithmeticError("failed evaluation")

    known = FieldSample(FieldStatus.VALID, (1., 0., 0.))
    fine = Region((ObservationPlane.axial("edge", 0.),), lambda p, t: FieldSample(FieldStatus.MISSING))
    coarse = Region((), lambda p, t: known)
    field = SimpleNamespace(regions=(fine, coarse))
    args = dict(positions_m=[[0., 0., 0.], [0., 0., 1.]], time_s=0., quantity="electric_v_m", condition="test")
    assert measure(field, **args).status.tolist() == ["missing", "valid"]
    field.regions = (replace(fine, batch=fail), coarse)
    with pytest.raises(ArithmeticError, match="failed evaluation"):
        measure(field, **args)


def test_installed_boundaries_and_stencils_survive_round_trip():
    from scipy.spatial.transform import Rotation

    from msdesign.fields.multipole import MultipoleField
    from msdesign.geometry.electrodes import Body
    from msdesign.geometry.solids import Cylinder
    from msdesign.geometry.shapes import boundary_distance_m, normal_component

    axes = (np.linspace(-.001, .001, 5),)*3
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    for angle in np.deg2rad([0., 15., 30., 45., 90.]):
        c, s = np.cos(angle), np.sin(angle)
        pose = Placement([[c, -s, 0], [s, c, 0], [0, 0, 1]], [.1, .05, .01])
        domain = GridDomain("grid", axes, grid, placement=pose)
        samples = measure(domain, pose.position(grid), 0., quantity="electric_v_m", condition="grid")
        np.testing.assert_allclose(samples.values, pose.vector(grid), atol=1e-18, rtol=0.)
        edge = pose.position([[x, y, .0005] for x, y in
                              ((.001, 0), (-.001, 0), (0, .001), (0, -.001), (.001-1e-9, 0), (.001+1e-9, 0))])
        rod = Body("rod", Cylinder(.001, .002), pose)
        aperture = ObservationPlane.axial("entrance", 0., radius_m=.001).placed(pose, instance="a")
        field = MultipoleField(2, .001, 0., .002, StaticDrive(1.), placement=pose)
        assert rod.contains(edge).tolist() == [False]*4 + [True, False]
        assert [field.sample(p, 0.).status is FieldStatus.VALID for p in edge] == rod.contains(edge).tolist()
        assert aperture.in_aperture(edge).tolist() == [True]*5 + [False]
        zero = np.zeros_like(grid)
        zero[-1] = np.nan
        gap = GridDomain("gap", axes, zero, placement=pose)
        p = pose.position([[.0005+d, 0., 0.] for d in (-1e-9, 0., 1e-9)])
        assert [gap.sample(q, 0.).status for q in p] == [FieldStatus.VALID]*2 + [FieldStatus.MISSING]
        src = particles.ParticleRelease(physics.ion(100, 1), [1], [1.], [0.], p[1:2], [[0., 0., 1000.]])
        flight = tracing.trace_field(src, gap, duration_s=1e-7, max_step_s=1e-8, sample_times_s={1: [0., 1e-7]})
        np.testing.assert_allclose(flight.tracks[0].position_m[-1], p[1]+[0., 0., 1e-4], atol=1e-16, rtol=0.)

    tilted = Placement(Rotation.from_euler("zyx", [0., 45., 89.999], degrees=True).as_matrix())
    plane = ObservationPlane.axial("probe", 0.).placed(tilted, instance="a")
    tangent = tilted.vector([0., .001, 0.])
    assert boundary_distance_m(plane, tangent) == normal_component(tangent, plane.normal) == 0.
    assert boundary_distance_m(plane, tangent+1e-9*np.array(plane.normal)) > 0.
    for dz, count in ((0., 0), (1e-9, 1)):
        beam = particles.ParticleRelease(physics.ion(100, 1), [1], [1.], [0.],
                                         [tilted.position([0., -.001, -dz])], [tilted.vector([0., 1000., dz*1e6])])
        step = tracing.trace_field(beam, UniformField(FieldSample(FieldStatus.VALID, (0., 0., 0.))),
                                   duration_s=2e-6, max_step_s=2e-6, planes=(plane,))
        assert step.observation.direction.tolist() == [1]*count
    translated = Placement(translation_m=(.1, .05, .01))
    extent = Extent((-.001,)*3, (.001,)*3).placed(translated)
    window = FieldWindow("v1", "grid", extent, extent, extent, (.0005,)*3)
    coverage = Coverage(extent, (window,))
    data = GridDomain("grid", axes, grid, placement=translated, problem="v1")
    installed = ResponseBasis((data,), coverage=coverage).at_voltages({})
    for d, key in [(0., "grid"), (1e-9, None)]:
        p = np.add(extent.high_m, [d, 0., 0.])
        assert coverage.source_at(p) == key
        assert (installed.sample(p, 0.).status is FieldStatus.VALID) == (key is not None)
    unresolved = GridDomain("tiny", ([0., 1e-18], *axes[1:]), grid[:2], placement=translated)
    with pytest.raises(ValueError, match="(?i)distinguish"):
        unresolved.sample(translated.translation_m, 0.)


def test_vacuum_uses_only_dirichlet_faces():
    from msdesign.fields.grid import harmonic_interior

    x, y, z = np.indices((7, 3, 5), dtype=float)
    v = x*x-y*y+2*z
    expected = v[1:-1, 1:-1, 1:-1].copy()
    v[1:-1, 1:-1, 1:-1] = np.nan
    np.testing.assert_allclose(harmonic_interior(v), expected, atol=1e-12)
    v[0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="(?i)missing"):
        harmonic_interior(v)


def test_static_response_fixed_once_and_domains():
    from msdesign.geometry.electrodes import Body
    from msdesign.geometry.solids import Box

    # A and B have the same local name. Opposite unit slopes across a 1 mm gap.
    left, right = ("a", "plate"), ("b", "plate")
    axes = tuple(np.array([0., .001]) for _ in range(3))
    fixed = np.zeros((2, 2, 2, 3))
    fixed[..., 2] = 5000
    unit = {left: fixed/5, right: -fixed/5}
    gap = GridDomain("gap", axes, fixed, unit, problem="plates:1")
    mask = Body("wall", Box(.0005, .002, .001))
    guard = GridDomain("guard", (axes[0]*.6, *axes[1:]), fixed*0,
                       {right: fixed*0, left: fixed*0}, solids=(mask,), problem=gap.problem)
    domain = Extent((0.,)*3, (.001,)*3)
    solved = Extent(domain.low_m, (.0006, .001, .001))
    active = Extent(domain.low_m, (.0005, .001, .001))
    parent = FieldWindow("plates:1", "gap", domain, domain, domain, (.001,)*3)
    inner = FieldWindow("plates:1", "guard", solved, solved, active, (.0006, .001, .001))
    coverage = Coverage(domain, (parent, inner))
    with pytest.raises(ValueError, match="(?i)joint problem"):
        ResponseBasis((guard, gap))
    from msdesign.fields.accuracy import FieldAccuracy, Resolution
    basis = ResponseBasis((gap, guard), coverage=coverage)
    accuracy = FieldAccuracy(Resolution.isotropic(.001))
    basis.require_reuse("plates:1", accuracy=accuracy)
    with pytest.raises(ValueError, match="resolution"):
        basis.require_reuse("plates:1", accuracy=FieldAccuracy(Resolution.isotropic(.0009)))
    with pytest.raises(ValueError, match="coverage"):
        ResponseBasis((gap,)).require_reuse("plates:1", accuracy=accuracy)
    with pytest.raises(ValueError, match="revision"):
        ResponseBasis((replace(gap, problem=None),)).require_reuse(None)
    for wrong in (None, "separate-plate:1"):
        with pytest.raises(ValueError, match="(?i)revision"):
            ResponseBasis((gap, replace(guard, problem=wrong)), coverage=coverage)
    assert coverage.source_at((.0005,)*3) == "guard"
    assert coverage == Coverage(domain, (inner, parent))
    with pytest.raises(ValueError, match="(?i)stitched"):
        Coverage(domain, (parent, replace(inner, problem="different")))
    with pytest.raises(ValueError, match="(?i)overlap"):
        Coverage(domain, (parent, replace(inner, reliable=active)))
    with pytest.raises(ValueError, match="(?i)hole"):
        Coverage(domain, (inner,))
    point = [.00075, .0005, .0005]
    from msdesign.fields.weighting import Weighting
    pickup = Weighting(left, "plates:1", {left: 1., right: 0.})
    sample = pickup.from_basis(basis, [point], accuracy=accuracy)
    assert sample.psi is None and sample.per_m[0] == pytest.approx([0., 0., 1000.])
    with pytest.raises(ValueError, match="terminal"):
        pickup.from_basis(basis, [point], inputs_v={left: 1., right: 1.})
    settings = {right: 5., left: 12.}
    a = basis.at_voltages(settings)
    settings[left] = 0.
    b = basis.at_voltages({left: 1., right: 4.})
    for field, difference_v in ((a, 12.), (b, 2.), (a, 12.)):
        sample = field.sample(point, 0.)
        assert sample.status is FieldStatus.VALID and sample.magnetic_t is None
        assert sample.electric_v_m == pytest.approx([0., 0., difference_v/.001], abs=1e-10)
    assert a.sample([.0005]*3, 0.).electric_v_m.tolist() == [0, 0, 0]
    assert a.sample([0., .0005, .0005], 0.).status is FieldStatus.SOLID
    assert a.sample([.002, .0005, .0005], 0.).status is FieldStatus.OUTSIDE
    alternate = replace(gap, fixed_v_m=fixed*2)
    assert replace(a, basis=ResponseBasis((alternate,))).sample(point, 0.).electric_v_m[2] == pytest.approx(17000.)
    for wrong in ({left: True, right: 5}, {left: 1}, {left: 1, ("c", "plate"): 5}, [1, 5]):
        with pytest.raises(ValueError):
            basis.at_voltages(wrong)
    with pytest.raises(ValueError):
        ResponseBasis((gap, replace(guard, per_volt={right: fixed})))
    with pytest.raises(ValueError):
        replace(gap, solids=(lambda p: True,))
    fixed[0, 0, 0] = np.nan
    assert a.sample(point, 0.).electric_v_m[2] == pytest.approx(12000.)
    assert a.basis is b.basis is basis
    for order in ((left, right), (right, left)):
        cancelled = basis.at_voltages(dict.fromkeys(order, 1e16))
        assert cancelled.sample(point, 0.).electric_v_m[2] == 5000.
    for data in (gap.axes_m[0], gap.per_volt[left], gap.fixed_v_m, sample.electric_v_m):
        with pytest.raises(ValueError):
            data.setflags(write=True)
    missing = replace(gap, name="fine", fixed_v_m=fixed)
    overlay = ResponseBasis((missing, gap), coverage=Coverage(domain, (
        parent, replace(parent, source="fine", active=active)))).at_voltages({left: 0, right: 0})
    assert overlay.sample([.0004]*3, 0.).status is FieldStatus.MISSING
    assert overlay.sample(point, 0.).status is FieldStatus.VALID
    assert overlay.sample([.001]*3, 0.).status is FieldStatus.VALID
    unit[left][0, 0, 0] = np.nan
    partial = ResponseBasis((replace(gap, per_volt=unit),))
    assert partial.at_voltages({left: 0, right: 1}).sample(point, 0.).status is FieldStatus.VALID
    assert partial.at_voltages({left: 1, right: 0}).sample(point, 0.).status is FieldStatus.MISSING


def test_installed_quadrupoles_keep_independent_modes_and_rotate_their_fields():
    rods = round_rods(2, .002, .001, 0., .01)
    rf = RFDrive(10., 1e6)
    from msdesign.fields.wiring import Wiring
    a, b = (rods.wiring(name) for name in ("A", "B"))
    ka, kb = ("A", "rf"), ("B", "rf")
    dc = {(name, "dc"): StaticDrive(0) for name in "AB"}
    separate = Wiring.join(a, b).bind(dc | {ka: rf, kb: rf}).updated({kb: StaticDrive(3.)})
    shared = Wiring.join(a, b, shared=((kb, ka),))
    linked = shared.bind(dc | {ka: rf}).updated({ka: StaticDrive(3.)})
    assert separate.voltages_v(0.)[("A", "even")] == rf.voltage_v(0.)
    assert linked.voltages_v(0.) == {(name, g): v for name in "AB" for g, v in (("even", 3.), ("odd", -3.))}
    with pytest.raises(ValueError, match="(?i)shared supply"):
        Wiring.join(a, b, shared=((kb, ka), (ka, kb)))
    with pytest.raises(ValueError, match="(?i)duplicate"):
        Wiring.join(a, a)
    pose = Placement([[0, 0, 1], [1, 0, 0], [0, 1, 0]], [.05, .02, 0.])
    ref = MultipoleField(2, .002, 0., .01, StaticDrive(3.))
    installed = MultipoleField(2, .002, 0., .01, separate.channels[kb], instance="B", placement=pose)
    p = (.001, .0002, .005)
    assert installed.sample(p, 0.).status == FieldStatus.OUTSIDE
    np.testing.assert_allclose(installed.sample(pose.position(p), 0.).electric_v_m,
                               pose.vector(ref.electric_v_m(p, 0.)))
    assert installed.potential_v(pose.position(p), 0.) == pytest.approx(ref.potential_v(p, 0.))


def test_installed_dynamic_fields_and_clock_edges():
    axes = ([0., 1., 3.], [0., 2.], [0., 4.])
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    pose = Placement([[0,-1,0],[1,0,0],[0,0,1]], [10, 4, 8])
    a, b = ("first", "x"), ("next", "x")
    basis = ResponseBasis((GridDomain("rotated", axes, xyz, {a: xyz, b: -xyz}, placement=pose),))
    rf = RFDrive(2, 1, stop_s=.5)
    table = DriveTable({a: SumDrive((rf, StaticDrive(1))), b: PulseDrive(4, .25, .75)})
    active = basis.driven_by(table)
    candidate = basis.driven_by(table.updated({b: StaticDrive(0)}))
    assert active.breaks_s == (.25, .5, .75)
    point = pose.position((2., 1., 2.))
    for field, t, scale in ((active, .25, 0), (candidate, .25, 4), (active, .5, -2), (active, .75, 2)):
        sample = field.sample(point, t)
        assert sample.electric_v_m == pytest.approx(scale*np.array([-1., 2., 2.]))
    with pytest.raises(TypeError):
        table.channels[a] = StaticDrive(1)
    with pytest.raises(ValueError):
        table.updated({("other", "x"): StaticDrive(1)})
    with pytest.raises(ValueError):
        active.sample(point, np.inf)
    with pytest.raises(ValueError):
        FieldSample(FieldStatus.SOLID, (0,0,0))
    magnet = UniformField(FieldSample(FieldStatus.VALID, magnetic_t=(0,0,1)))
    assert magnet.sample(point, .25).electric_v_m is None


def test_drive_uses_the_represented_time_before_comparison_or_phase():
    t = np.array([2e-6, 12e-6, .10000003], dtype=np.float32)
    pulse = PulseDrive(np.float32(100), 2e-6, 12e-6)
    assert float(t[0]) < pulse.start_s and pulse.voltage_v(t)[0] == 0.
    for drive in (pulse, RFDrive(np.float32(70), np.float32(1.1e6)), StaticDrive(12)):
        assert drive.voltage_v(t).dtype == np.float64
        np.testing.assert_array_equal(drive.voltage_v(t), drive.voltage_v(t.astype(np.float64)))
        for bad in ([True, 1], np.nan, np.inf):
            with pytest.raises(ValueError):
                drive.voltage_v(bad)
    with pytest.raises(ValueError):
        StaticDrive(False)


def test_scan_conditions_and_empty_drive_iterator(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from msdesign.compute import flight
    from msdesign.adapters.simion.geometry import native_gem, plate_gem
    from msdesign.geometry.layout import Instance, Layout
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.terminal import TrackEnd
    from research.rf_drive_scan import run as rf
    from research.static_response import run as dc

    empty = rf.run_case(None, None, executable=None, drives=iter(()))
    assert not empty["results"] and empty["first_result_s"] is None and not empty["attempts"]
    for guide in (replace(rf.RODS, angle_rad=.2), round_rods(3, .004, .002, .001, .009)):
        with pytest.raises(ValueError, match="aligned"):
            rf.run_case(None, None, executable=None, geometry=guide, compare_reference=True)
    assert dc.run_case(None, None, executable=None, voltages_v=())["basis"] is None
    placed = Instance("rf", Placement(translation_m=(.015, .015, 0.)), electrodes=rf.RODS.electrodes)
    rods = Layout("rods", (placed,))
    projected = native_gem(rods.electrode_geometry, surface="none", pitch_m=.00025, extent_m=(.03, .03, .011))
    gem, groups = projected.gem, projected.groups
    assert groups == {("rf", "even"): 1, ("rf", "odd"): 2}
    assert gem.count("e(1)") == gem.count("e(2)") == 2
    assert "cylinder3d(23.592,15,1,23.592,15,9,4.592)" in gem
    with pytest.raises(ValueError, match="(?i)domain"):
        native_gem(rods.electrode_geometry, surface="none", pitch_m=.00025, extent_m=(.02, .02, .011))
    assert "box3d(0,0,10,4,4,11)" in plate_gem(pitch_m=.00025, width_m=.004, gap_m=.01, backing_m=.001)[0]

    # Use real request keys. Stop before staging files or launching a solver.
    def native(op, *, fresh=False, **kwargs):
        work = tmp_path / op.key / ("fresh" if fresh else "original")
        if op.kind == "prepare":
            work.mkdir(parents=True, exist_ok=True)
            groups = '[["rf_quad","even"],["rf_quad","odd"]]' if "rf-quad" in op.key else '[["plates","lower"],["plates","upper"]]'
            (work/"field.json").write_text('{"groups":'+groups+',"owners":[]}')
            for ext in ("pa0", "pa1", "pa2", "pa#"):
                (work/("field."+ext)).write_bytes(b"fixture")
        return work

    from msdesign.execution.runner import Run
    run = Run(tmp_path)
    monkeypatch.setattr(run, "inputs", SimpleNamespace(identify=lambda _: "fixture"))
    monkeypatch.setattr(run, "submit", native)
    def recorded(work, source, reader, tracks, planes, max_bracket_s):
        ends = tuple(TrackEnd(pid, StopReason.DOMAIN_EXIT, complete=True) for pid in source.particle_id)
        rows = [(source.particle_id[0], k*1e-5, planes[0].center_m, planes[0].normal, 0, 1, k)
                for k in (1, 2)]
        return Observation.from_crossings(source, planes, rows, ends, method=str(work))

    monkeypatch.setattr(flight, "_observe", recorded)
    (tmp_path/"offline.exe").write_bytes(b"fixture")
    seed = tmp_path / "seed.iob"
    seed.write_bytes(b"seed")
    drives = (RFDrive(70., 1.1e6, waveform=w) for w in ("sine", "cosine", "sine"))
    with pytest.raises(ValueError, match="(?i)continuous"):
        rf.run_case(None, None, executable=None, drives=[RFDrive(7, 1), RFDrive(7, 1, stop_s=1)])
    with pytest.raises(ValueError):
        dc.run_case(None, None, executable=None, voltages_v=[True])
    with pytest.raises(ValueError, match="(?i)unique"):
        dc.run_case(None, None, executable=None, planes=(dc.PLANES[0],)*2)
    with pytest.raises(ValueError):
        dc.run_case(None, None, executable=None, max_step_s=True)
    from msdesign.components.multipole import SegmentStack, Taper
    with pytest.raises(ValueError, match="constant-aperture"):
        rf.run_case(run, seed, executable=tmp_path/"offline.exe", drives=rf.DRIVES,
                    geometry=replace(rf.RODS, route=Taper(.003)))
    single = replace(rf.RODS, segments=SegmentStack((("", .008),), (), ""))
    with pytest.raises(ValueError, match="outside domain"):
        rf.run_case(None, None, executable=None, geometry=single, center_m=.004, compare_reference=True)
    result, = rf.run_case(run, seed, executable=tmp_path/"offline.exe", geometry=single, drives=rf.DRIVES[:1])["results"]
    assert result["transmission"] == .25
    a, b, again = rf.run_case(run, seed, executable=tmp_path/"offline.exe", drives=drives)["results"]
    assert a is not again and a["observation"] is again["observation"]
    assert again["reused_from"] == 0 and again["wall_s"] == 0.
    assert again["extract_s"] == again["analysis_s"] == 0.
    assert 0 <= a["extract_s"] + a["analysis_s"] <= a["wall_s"]
    assert (a["waveform"], b["waveform"]) == ("sine", "cosine")
    assert a["work"] != b["work"]
    assert a["population"] == (2, 4.) and a["arrivals"] == (1, 1.)
    assert a["transmission"] == b["transmission"] == .25
    first = a["observation"].select(plane=a["observation"].planes[0], direction=1, crossing=1)
    beam, phase = rf.exit_statistics(first, placement=Placement(translation_m=(.015, .015, 0.)),
                                     rf=RFDrive(70., 1.1e6), min_axial_speed_m_s=.1)
    assert beam.statistics.sample == a["arrivals"] and phase.resultant == pytest.approx(1.)

    scan = dc.run_case(run, seed, executable=tmp_path/"offline.exe", voltages_v=iter((30., 60., 30.)), planes=iter(dc.PLANES), fresh_a=True)
    assert scan["observations"][0] is scan["observations"][2]
    assert scan["reused_from"] == [None, None, 0, None]
    assert scan["basis_prepare_wall_s"] <= scan["first_result_s"] <= scan["elapsed_s"]
    assert scan["extract_s"][2] == 0 and not scan["attempts"]
    assert all(obs.planes == dc.PLANES for obs in scan["observations"])
    assert scan["voltages_v"] == (30., 60., 30., 30.)
    assert scan["work"] == [obs.method for obs in scan["observations"]]
    first, second, reused, independent = scan["work"]
    assert first == reused and len({first, second, independent}) == 3


def test_native_response_uses_named_channels_and_canonical_volts(tmp_path):
    from msdesign.adapters.simion import basis_request
    from msdesign.adapters.simion.geometry import numbered_voltages, plate_gem
    from msdesign.store.assets import Inputs

    gem = plate_gem(pitch_m=.00025, width_m=.004, gap_m=.01, backing_m=.001)
    a, b = ("plates", "lower"), ("plates", "upper")

    binary = tmp_path/"offline.exe"
    binary.write_bytes(b"fixture")

    def key(tolerance):
        return basis_request(Inputs(), gem, tolerance, executable=binary, namespace="test")[0].key

    assert key(1e-7) != key(1e-6)
    assert numbered_voltages(gem[1], {b: 0., a: 70.}) == numbered_voltages(gem[1], {a: 70, b: 0})
    for bad in ({a: False, b: 0}, {a: np.inf, b: 0}, {a: 70}, {a: 70, ("other", "upper"): 0}):
        with pytest.raises(ValueError):
            numbered_voltages(gem[1], bad)


def test_rf_probe_translation_checks_coordinates_units_and_interpolation(tmp_path):
    import json
    from itertools import product
    from msdesign.adapters.simion.probes import read_field_samples
    from research.rf_drive_scan.run import _sampled_field, RODS

    xy = np.array([0., .001])
    z = np.array([0., .002])
    raw = [[x, y, h, 0., x*1e6, -y*1e6, 0.] for x, y, h in product(xy, xy, z)]
    path = tmp_path / "field_samples.json"
    path.write_text(json.dumps({"xyz_m_V_Exyz_V_m": raw}))
    drive = RFDrive(70., 1e6)
    points = list(product(xy, xy, z))
    potential, unit = read_field_samples(tmp_path, points)
    for array in (potential, unit):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    _, projection = RODS.balanced_response("rf_quad")
    reference = _sampled_field(unit, xy, z, problem="rods:1")
    reference.require_reuse("rods:1")
    with pytest.raises(ValueError, match="revision"):
        reference.require_reuse("rods:moved")
    field = reference.driven_by(
        RODS.group_drives("rf_quad", drive), projection=projection)
    sample = field.sample([.0005, .00025, .001], .25e-6)
    assert sample.electric_v_m == pytest.approx((35000., -17500., 0.))
    path.write_text(json.dumps({"xyz_m_V_Exyz_V_m": raw[::-1]}))
    with pytest.raises(ValueError, match="(?i)reordered"):
        read_field_samples(tmp_path, points)
    raw[0][4] = np.inf
    path.write_text(json.dumps({"xyz_m_V_Exyz_V_m": raw}))
    with pytest.raises(ValueError):
        read_field_samples(tmp_path, points)


def _beam():
    return particles.ParticleRelease(physics.ion(100, 1), [17], [1.], [0.],
                                     [[0., 0., .001]], [[0., 0., 1000.]])


def _uniform(ez=0.):
    return UniformField(FieldSample(FieldStatus.VALID, [0., 0., ez]))


def _zero_outside(slab):
    """Manufactured discontinuity for testing the integrator only."""
    from types import SimpleNamespace
    regions = (*slab.regions, Region((), _uniform().sample))
    return SimpleNamespace(breaks_s=slab.breaks_s, regions=regions,
                           sample=lambda p, t: sample_regions(regions, p, t))


def test_dense_turn_is_not_a_tangent_or_an_output_sample():
    from msdesign.fields.electric import AxialField

    src = _beam()
    ez = -1e9/src.species.charge_to_mass_c_kg
    monitor = ObservationPlane.axial("out", .001375)
    turn = ObservationPlane.axial("turn", .0015)
    options = dict(planes=(monitor, turn), duration_s=2e-6)
    exact = tracing.trace_axial(src, AxialField([0., .003], [ez]), **options).observation

    class Independent:
        breaks_s = ()

        def sample(self, position_m, time_s):
            return FieldSample(FieldStatus.VALID, (0., 0., ez))

    for step in (2e-6, 1e-6, .05e-6):
        result = tracing.trace_field(src, Independent(), max_step_s=step, **options)
        obs = result.observation
        assert obs.direction.tolist() == [1, -1]
        assert obs.plane_index.tolist() == [0, 0]
        np.testing.assert_allclose(obs.time_s, exact.time_s, atol=1e-17, rtol=0.)
    stopped = tracing.trace_field(src, Independent(), max_step_s=2e-6, **options,
                                  stop_on=(monitor, 1), sample_times_s={17: [1e-6]})
    assert stopped.observation.direction.tolist() == [1]
    assert stopped.tracks[0].time_s == pytest.approx([0., .5e-6], abs=1e-17)


def test_grid_trial_is_rejected_before_committing_any_crossings():
    from msdesign.tracing.solvers.field import FieldUnavailable

    grid = GridDomain("bore", ([-.004, .004],)*2+([0., .01],), np.zeros((2, 2, 2, 3)), {})
    field = ResponseBasis((grid,)).at_voltages({})
    monitor = ObservationPlane.axial("exit", .0099)
    for step in (2e-6, .4e-6, .05e-6):
        result = tracing.trace_field(_beam(), field, planes=(monitor,), stop_on=(monitor, 1),
                                     max_step_s=step, duration_s=12e-6)
        assert result.observation.time_s == pytest.approx([8.9e-6], abs=1e-17)
        assert result.observation.ends[0].reason is StopReason.PLANE
    edge = ObservationPlane.axial("edge", .01)
    opts = dict(planes=(edge,), max_step_s=2e-6, duration_s=12e-6)
    with pytest.raises(FieldUnavailable) as failure:
        tracing.trace_field(_beam(), field, **opts)
    assert failure.value.status is FieldStatus.OUTSIDE and failure.value.particle_id == 17
    assert failure.value.last.position_m[2] == pytest.approx(.01, abs=1e-15)
    end = tracing.trace_field(_beam(), field, **opts, boundaries=(Limit(edge),)).observation
    assert end.time_s == pytest.approx([9e-6], abs=1e-17)
    assert end.ends[0].boundary.target == edge.key and end.ends[0].loss is None


def test_joint_endpoints_and_thin_region_reentry():
    a, b = ("first", "x"), ("next", "x")
    zero = np.zeros((2, 2, 2, 3))
    axes = ([-.004, .004],)*2+([.00199, .00201],)
    data = dict(baseline_v={a: 5., b: -1.}, endpoints_v={a: {a: 6., b: -1.}, b: {a: 5., b: -2.}},
                baseline_v_m=zero+[0, 0, 10], endpoints_v_m={a: zero+[0, 0, 12], b: zero+[0, 0, 13]})
    grid = GridDomain.from_endpoints("local", axes, **data)
    field = ResponseBasis((grid,)).at_voltages({b: -2., a: 6.})
    assert field.sample([0., 0., .002], 0.).electric_v_m.tolist() == [0., 0., 15.]
    with pytest.raises(ValueError, match="wrong electrode"):
        GridDomain.from_endpoints("local", axes, **(data | {"endpoints_v": {a: data["endpoints_v"][b],
                                                                          b: data["endpoints_v"][a]}}))
    src = _beam()
    local = replace(grid, fixed_v_m=zero+[0., 0., 1e9/src.species.charge_to_mass_c_kg])
    mirror = Wall(ObservationPlane.axial("wall", .003), BoundaryKind.WALL, "reflect")
    combined = _zero_outside(ResponseBasis((local,)).at_voltages(data["baseline_v"]))
    for step in (4e-6, .1e-6):
        obs = tracing.trace_field(src, combined, planes=(mirror.surface,), boundaries=(mirror,),
                                  duration_s=4e-6, max_step_s=step).observation
        assert obs.velocity_m_s[0, 2] == pytest.approx(sqrt(1000**2 + 2e9*20e-6), abs=1e-8)
        assert obs.ends[0].last.velocity_m_s[2] == pytest.approx(-1000., abs=1e-8)
    c, s = np.cos(np.pi/6), np.sin(np.pi/6)
    pose = Placement([[c,0,s], [0,1,0], [-s,0,c]], [.0034, -.002, -.00165])
    rotated = ResponseBasis((replace(local, placement=pose),)).at_voltages(data["baseline_v"])
    beam = replace(src, position_m=pose.position(src.position_m), velocity_m_s=pose.vector(src.velocity_m_s))
    result = tracing.trace_field(beam, _zero_outside(rotated), duration_s=4e-6, max_step_s=4e-6)
    v = pose.vector((0., 0., sqrt(1000**2 + 2e9*20e-6)))
    assert result.observation.ends[0].last.velocity_m_s == pytest.approx(v, abs=1e-8)


def test_simultaneous_observation_and_wall_replaces_later_motion():
    probe, wall, late = (ObservationPlane.axial(name, z) for name, z in
                         (("probe", .002), ("hit", .003), ("late", .004)))
    bounce = Wall(wall, BoundaryKind.ELECTRODE, "reflect")
    contact = replace(bounce, action="absorb")
    opts = dict(planes=(probe, wall, late), max_step_s=4e-6)
    for deadline in (2e-6, 4e-6):
        obs = tracing.trace_field(_beam(), _uniform(), duration_s=deadline, stop_on=(wall, 1),
                                  boundaries=(contact,), **opts).observation
        assert obs.plane_index.tolist() == [0, 1]
        end = obs.ends[0]
        assert end.loss is Loss.ABSORBED and end.boundary.target == wall.key
        assert end.boundary.time_s == end.stop_s == obs.time_s[-1]
    for pair in ((contact, bounce), (bounce, contact)):
        with pytest.raises(ValueError, match="(?i)conflict"):
            tracing.trace_field(_beam(), _uniform(), duration_s=4e-6, boundaries=pair, **opts)
    jump = PotentialStep(probe, .1)
    result = tracing.trace_field(_beam(), _uniform(), duration_s=4e-6, boundaries=(bounce, jump),
                                 sample_times_s={17: []}, **opts)
    obs, track = result.observation, result.tracks[0]
    assert obs.plane_index.tolist() == [0, 1, 0] and obs.direction.tolist() == [1, 1, -1]
    assert obs.ends[0].boundary.reflected and obs.ends[0].last.velocity_m_s[2] == pytest.approx(-1000.)
    speed = sqrt(1e6 - .2*_beam().species.charge_to_mass_c_kg)
    assert track.velocity_m_s[:, 2] == pytest.approx([1000., 1000., speed, speed, -speed, -speed, -1000., -1000.])
    with pytest.raises(ValueError, match="(?i)insufficient normal energy"):
        tracing.trace_field(_beam(), _uniform(), duration_s=4e-6,
                            boundaries=(PotentialStep(probe, 2.),), **opts)


def test_tilted_jump_keeps_tangential_motion_and_electromagnetic_balance():
    src = _beam()
    normal = np.array([.6, 0., .8])
    face = ObservationPlane("prism", [0., 0., .002], "first", normal=normal)
    step = PotentialStep(face, .1)
    qm = src.species.charge_to_mass_c_kg
    opts = dict(planes=(face,), stop_on=(face, 1), max_step_s=3e-6, duration_s=3e-6)
    result = tracing.trace_field(src, _uniform(-100.), boundaries=(step,), **opts)
    before = result.observation.velocity_m_s[0]
    after = np.array(result.observation.ends[0].last.velocity_m_s)
    assert before[2] == pytest.approx(sqrt(1e6-2*qm*.1))
    assert np.cross(after-before, normal) == pytest.approx([0.]*3, abs=1e-10)
    assert np.dot(after, after) == pytest.approx(np.dot(before, before)-2*qm*.1)
    e = UniformField(FieldSample(FieldStatus.VALID, [0., -1000., 0.]))
    b = UniformField(FieldSample(FieldStatus.VALID, magnetic_t=[1., 0., 0.]))
    straight = tracing.trace_field(src, e, magnetic_field=b, **opts).observation
    assert straight.time_s == pytest.approx([1e-6], abs=1e-16)
    np.testing.assert_array_equal(straight.velocity_m_s, src.velocity_m_s)


def test_multiple_axial_regions_and_signed_return_agree_with_closed_form():
    from msdesign.fields.electric import AxialField

    src = _beam()
    field = AxialField([0., .002, .003, .005], [0., 100., -1000.])
    planes = tuple(ObservationPlane.axial(str(i), z) for i, z in enumerate([.002, .003, .0033]))
    options = dict(planes=planes, stop_on=(planes[0], -1), duration_s=6e-6)
    exact = tracing.trace_axial(src, field, **options).observation
    for result in (tracing.trace_axial_reference(src, field, **options),
                   tracing.trace_field(src, field, max_step_s=6e-6, **options)):
        obs = result.observation
        assert obs.direction.tolist() == [1, 1, 1, -1, -1, -1]
        assert obs.plane_index.tolist() == exact.plane_index.tolist()
        np.testing.assert_allclose(obs.time_s, exact.time_s, atol=1e-16, rtol=0.)
        np.testing.assert_allclose(obs.velocity_m_s, exact.velocity_m_s, atol=1e-7, rtol=0.)
        assert obs.ends[0].reason is StopReason.PLANE


def test_hidden_invalid_stencils_and_masked_solids_are_not_impacts():
    from msdesign.geometry.electrodes import Body
    from msdesign.geometry.solids import Box, Cylinder
    from msdesign.tracing.solvers.field import FieldUnavailable

    axes = ([-.004, .004],)*2+([0., .00214999, .00215, .00215001, .01],)
    zero = np.zeros((2, 2, 5, 3))
    missing = zero.copy()
    missing[:, :, 2] = np.nan
    slab = GridDomain("local", axes, missing, {})
    opts = dict(max_step_s=4e-6, duration_s=4e-6)

    def installed(grid):
        return _zero_outside(ResponseBasis((grid,)).at_voltages({}))

    with pytest.raises(FieldUnavailable) as failure:
        tracing.trace_field(_beam(), installed(slab), **opts)
    assert failure.value.status is FieldStatus.MISSING
    assert failure.value.last.position_m[2] == pytest.approx(.00214999, abs=1e-16)
    front = ObservationPlane.axial("guard", .00215, "guide")
    for shape in (Box(.001, .001, 1e-8), Cylinder(.001, 1e-8)):
        mask = Body("guard", shape, Placement(translation_m=front.center_m))
        field = installed(replace(slab, fixed_v_m=zero, solids=(mask,)))
        with pytest.raises(FieldUnavailable) as failure:
            tracing.trace_field(_beam(), field, **opts)
        assert failure.value.status is FieldStatus.SOLID
        wall = Wall(front, BoundaryKind.ELECTRODE, "stop")
        obs = tracing.trace_field(_beam(), field, boundaries=(wall,), **opts).observation
        assert obs.ends[0].boundary.target == front.key and obs.ends[0].loss is None


def test_temporary_radial_exit_and_aperture_plate_are_separate_conditions():
    from msdesign.geometry.shapes import RoundSide

    disk = ObservationPlane("hole", (0., 0., 0.), radius_m=.000375)
    side = RoundSide(disk, .004)
    src = replace(_beam(), velocity_m_s=[[1000., 0., 1000.]])
    field = UniformField(FieldSample(FieldStatus.VALID, [-1e9/src.species.charge_to_mass_c_kg, 0., 0.]))
    opts = dict(duration_s=2e-6, max_step_s=2e-6)
    result = tracing.trace_field(src, field, boundaries=(Limit(side, StopReason.APERTURE),), **opts)
    end = result.observation.ends[0]
    assert end.stop_s == pytest.approx(.5e-6, abs=1e-17)
    assert end.reason is StopReason.APERTURE and end.loss is None and end.boundary is None
    opening = replace(disk, center_m=(0., 0., .002))
    plate = Wall(opening, BoundaryKind.ELECTRODE, "absorb", outside_aperture=True)
    for beam, count, reason in ((src, 0, StopReason.CONTACT), (_beam(), 1, StopReason.DURATION)):
        obs = tracing.trace_field(beam, _uniform(), planes=(opening,), boundaries=(plate,), **opts).observation
        assert len(obs.time_s) == count and obs.ends[0].reason is reason


def test_finite_bore_entry_inner_wall_and_exterior_in_one_step():
    from msdesign.geometry.electrodes import Body, IdealGrid
    from msdesign.geometry.shapes import normal_at
    from msdesign.geometry.solids import Cylinder, bored

    tube = Body("tube", bored(Cylinder(.008, .001), Cylinder(.002, .001)))
    front, back, outer, inner = tube.faces
    assert front.in_aperture([.002, 0, 0]) and not back.in_aperture([0, 0, .001])
    assert front.scaled(2.).inner_radius_m == .004
    assert inner.signed_distance_m([0, 0, 0]) == .002
    np.testing.assert_array_equal(normal_at(inner, [.002, 0, 0]), [-1., 0., 0.])
    with pytest.raises(ValueError, match="(?i)inner radius"):
        replace(front, inner_radius_m=.008)
    with pytest.raises(ValueError, match="(?i)ideal grid"):
        IdealGrid(front, "x")
    walls = tuple(Wall(f, BoundaryKind.ELECTRODE, "stop") for f in tube.faces)
    for x, vx, face, us in ((.002023, 0, front, 1.), (.0005, 1000, inner, 1.5),
                            (.0095, -1000, outer, 1.5), (.00199, 0, None, 3.), (.009, 0, None, 3.)):
        src = replace(_beam(), position_m=[[x, 0, -.001]], velocity_m_s=[[vx, 0, 1000.]])
        end = tracing.trace_field(src, _uniform(), boundaries=walls,
                                  max_step_s=3e-6, duration_s=3e-6).observation.ends[0]
        assert (end.boundary.target if end.boundary else None) == (face.key if face else None)
        assert end.stop_s == pytest.approx(us*1e-6, abs=1e-19)


def test_installed_material_first_hit_with_two_crossings_and_hole():
    from msdesign.geometry.electrodes import Body
    from msdesign.geometry.material import clearance_m
    from msdesign.geometry.solids import Boolean, Box, Cylinder, Frustum, Moved

    def fly(body, position, velocity, action="stop"):
        beam = replace(_beam(), position_m=[position], velocity_m_s=[velocity])
        walls = Wall.on_body("A", body, kind="electrode", action=action)
        return tracing.trace_field(beam, _uniform(), boundaries=walls,
                                   duration_s=1e-6, max_step_s=1e-6)

    # Native ID 107 missed this rod. Both endpoints of the trial step are in vacuum.
    rod = Body("x_plus", Cylinder(.0005, .002), Placement(translation_m=(.0015, 0, -.0025)))
    result = fly(rod, [0, .000375, -.0015], [3000, 0, 0])
    hit, = result.contacts
    assert hit.event.target == ("A", "x_plus") and hit.surface == ("x_plus", "radius")
    assert hit.incident.time_s == pytest.approx((.0015-sqrt(.0005**2-.000375**2))/3000, abs=1e-19)
    assert hit.normal == pytest.approx((-sqrt(7)/4, .75, 0))
    assert clearance_m(rod, hit.incident.position_m) == pytest.approx(0, abs=1e-17)
    assert not fly(rod, [0, .0005, -.0015], [3000, 0, 0]).contacts  # tangent
    with pytest.raises(ValueError, match="(?i)start"):
        fly(rod, [.0015, 0, -.0015], [3000, 0, 0])
    assert not fly(rod, [.001, 0, -.0015], [-3000, 0, 0]).contacts

    # Offset, through-cut cone. Its cap and the cut-out part of the box are transparent.
    tool = Moved(Frustum(.0002, .0004, .001), Placement(translation_m=(.0001, 0, 0)))
    plate = Body("lens", Boolean("difference", Box(.003, .003, .001), (tool,)))
    assert not fly(plate, [.0001, 0, -.0005], [0, 0, 2000]).contacts
    hit, = fly(plate, [.0001, 0, .0005], [1000, 0, 0], "absorb").contacts
    assert hit.incident.time_s == pytest.approx(3e-7, abs=1e-19)
    assert hit.normal == pytest.approx(np.array([-1, 0, .2])/np.hypot(1, .2))
    assert hit.event.target == ("A", "lens")
    sliver = Body("foil", Box(.002, .002, 2e-7))
    hit, = fly(sliver, [0, 0, -.0005], [0, 0, 1000]).contacts
    assert hit.incident.time_s == pytest.approx(5e-7, abs=1e-19)


def test_contact_diagnostics_do_not_bridge_gaps_or_change_the_terminal():
    from msdesign.analysis.motion.history import compare_stops
    from msdesign.geometry.electrodes import Body, Electrode, ElectrodeSet
    from msdesign.geometry.solids import Box
    from msdesign.tracing.contacts import first_chord_entry, first_interior_sample, interior_samples

    beam = _beam()
    body = Body("thin", Box(.002, .002, 2e-7), Placement(translation_m=(0, 0, .002)))
    free = tracing.trace_field(beam, _uniform(), duration_s=2e-6, max_step_s=2e-6,
                               sample_times_s={17: []})
    solid = tracing.trace_field(beam, _uniform(), duration_s=2e-6, max_step_s=2e-6,
                                boundaries=Wall.on_body("B", body, kind="wall", action="stop"))
    track, = free.tracks
    from msdesign.tracing.snapshots import Snapshots
    assert np.isnan(Snapshots.from_motion(free, [1e-6]).position_m).all()
    frame = Snapshots.from_motion(free, [1e-6], max_gap_s=2e-6)
    assert frame.position_m[0, 0, 2] == pytest.approx(.002)
    assert len(track.segments(1e-6)) == 2
    with pytest.raises(ValueError, match="(?i)missing"):
        first_chord_entry(track, body, max_gap_s=1e-6)
    entry = first_chord_entry(track, body, max_gap_s=2e-6)
    assert entry.bracket_s == (0., 2e-6) and entry.time_s == pytest.approx(1e-6, abs=1e-19)
    geometry = ElectrodeSet.local("B", (Electrode(body, "plate"),))
    assert first_interior_sample(interior_samples(track, geometry)) is None  # Plate between frames.
    sampled = tracing.trace_field(beam, _uniform(), duration_s=2e-6, max_step_s=2e-6,
                                  sample_times_s={17: [1.00005e-6]}).tracks[0]
    rows = interior_samples(sampled, geometry)
    np.testing.assert_array_equal(rows["B", "thin"], [1])
    overlap = ElectrodeSet("overlap", (("B", Electrode(body, "plate")), ("A", Electrode(body, "plate"))))
    assert first_interior_sample(interior_samples(sampled, overlap)) == (1, {("B", "thin"), ("A", "thin")})

    def at_start(offset):
        return replace(body, placement=Placement(translation_m=(0., 0., track.position_m[0, 2]+offset)))

    with pytest.raises(ValueError, match="inside"):
        first_chord_entry(track, at_start(-1e-7), max_gap_s=2e-6)
    with pytest.raises(ValueError, match="inward"):
        first_chord_entry(track, at_start(0.), max_gap_s=2e-6)
    assert first_chord_entry(track, at_start(-2e-7), max_gap_s=2e-6) is None
    assert sampled.end.reason is StopReason.DURATION
    with pytest.raises(ValueError, match="membership"):
        interior_samples(track, geometry, contains=lambda key, points: True)
    assert track.end.reason is StopReason.DURATION
    assert compare_stops(free.observation, solid.observation)[0].distance_m is None
    assert compare_stops(solid.observation, solid.observation)[0].distance_m == 0.
    # Identical voltage, shape and arrival time cannot identify another installed body.
    other = tracing.trace_field(beam, _uniform(), duration_s=2e-6, max_step_s=2e-6,
                                boundaries=Wall.on_body("A", body, kind="wall", action="stop"))
    assert compare_stops(solid.observation, other.observation)[0].distance_m is None


def test_standing_on_an_interface_and_unresolved_events():
    from msdesign.fields.electric import AxialField

    src = replace(_beam(), velocity_m_s=[[0., 0., 0.]])
    f = AxialField([0., .001, .005], [-200., -50.])
    opts = dict(duration_s=1e-6, max_step_s=1e-6)
    exact = tracing.trace_axial(src, f, duration_s=1e-6).observation.ends[0].last
    y = tracing.trace_field(src, f, **opts).observation.ends[0].last
    assert y.velocity_m_s == pytest.approx(exact.velocity_m_s, abs=1e-9)
    with pytest.raises(ValueError, match="(?i)opposing"):
        tracing.trace_field(src, replace(f, ez_v_m=[100., -50.]), **opts)
    faces = (ObservationPlane.axial("a", .0015), ObservationPlane.axial("b", .00150001))
    with pytest.raises(ArithmeticError, match="(?i)order"):
        tracing.trace_field(_beam(), _uniform(), planes=faces, event_resolution_s=2e-11, **opts)


@pytest.mark.parametrize("order", (2, 3, 4))
def test_pulsed_multipoles_do_not_own_domain_exit_or_observation(order):
    from msdesign.fields.multipole import MultipoleField

    field = MultipoleField(order, .004, 0., .003, RFDrive(60., 1e6, stop_s=.77e-6), "guide")
    src = replace(_beam(), position_m=[[.00015, .0002, .001]])
    entrance, exit_face, _ = field.faces
    result = tracing.trace_field(src, field, planes=(entrance, exit_face), boundaries=(Limit(exit_face),),
                                 max_step_s=.2e-6, duration_s=3e-6, sample_times_s={17: [.77e-6]})
    obs = result.observation
    assert obs.time_s == pytest.approx([2e-6], abs=1e-17)
    assert obs.ends[0].boundary.target == ("guide", "z+")
    assert result.tracks[0].velocity_m_s[1] == pytest.approx(obs.velocity_m_s[0], abs=1e-9)


def test_missed_observation_aperture_is_not_a_physical_loss():
    from msdesign.analysis.beam.passage import final_transmission
    from msdesign.particles import ParticleRelease

    source = ParticleRelease(physics.ion(100, 1), [1], [1.], [0.], [[.002,0,.001]], [[0,0,1000.]])
    field = MultipoleField(2, .004, 0., .01, RFDrive(0., 1e6))
    plane = ObservationPlane.axial("monitor", .006, radius_m=.001)
    trace = tracing.trace_field(source, field, planes=(plane,), stop_on=(plane.key, 1),
                                boundaries=(Limit(field.faces[1]),),
                                max_step_s=field.drive.period_s/32, duration_s=10e-6)
    obs = trace.observation.select(plane=plane, direction=1)
    assert transmission(source, obs) == 0.
    assert obs.ends[0].reason is StopReason.DOMAIN_EXIT and obs.ends[0].loss is None
    assert obs.ends[0].stop_s == pytest.approx(9e-6)
    assert obs.ends[0].boundary.target == ("multipole", "z+")
    with pytest.raises(ValueError, match="(?i)unknown"):
        final_transmission(source, obs)


def test_pulsed_sampled_motion_uses_absolute_edges_not_output_spacing():
    axis = [-.02, .02]
    zero = np.zeros((2, 2, 2, 3))
    key = ("foreign", "pulse")
    domain = GridDomain("bore", (axis,)*3, zero, {key: zero+[0., 0., 1.]})
    field = ResponseBasis((domain,)).driven_by(DriveTable({key: PulseDrive(100., 2e-6, 4e-6)}))
    big = 2**53+1
    src = particles.ParticleRelease(physics.ion(100, 1), [big, 3], [1., 1.], [1e-6, 3e-6],
                                    [[0.,0.,0.]]*2, [[0.,0.,0.]]*2)
    options = dict(max_step_s=9e-6, stop_s=6e-6)
    sample = {3: [4e-6, 5e-6], big: [2e-6, 3e-6, 4e-6]}
    flight = tracing.trace_field(src, field, sample_times_s=sample, **options)
    first, second = flight.tracks
    assert first.particle_id == big and first.time_s[0] == 1e-6
    a = 100.*src.species.charge_to_mass_c_kg
    np.testing.assert_allclose(first.velocity_m_s[:,2], a*1e-6*np.array([0,0,1,2,2]), atol=1e-10, rtol=0)
    np.testing.assert_allclose(second.velocity_m_s[:,2], a*1e-6*np.array([0,1,1,1]), atol=1e-10, rtol=0)
    assert first.position_m[-1,2] == pytest.approx(6e-12*a, abs=1e-15)
    assert flight.observation.ends == tracing.trace_field(src, field, **options).observation.ends
    assert not flight.observation.planes
    with pytest.raises(ValueError, match="(?i)population"):
        tracing.trace_field(src, field, sample_times_s={3: []}, **options)
    missing = replace(domain, fixed_v_m=zero+np.nan)
    with pytest.raises(ValueError, match="missing"):
        tracing.trace_field(src, ResponseBasis((missing,)).at_voltages({key: 0}), **options)


def test_magnetic_rotation_crosses_oriented_plane_again_with_original_id():
    field = UniformField(FieldSample(FieldStatus.VALID, [0., 0., 0.], [0., 0., 1.]))
    plane = ObservationPlane("side", (0., 0., 0.), "sector", normal=(1., 0., 0.))
    src = particles.ParticleRelease(physics.ion(100, 1), [91], [1.], [3e-6],
                                    [[0.,0.,0.]], [[1000.,0.,0.]])
    omega = src.species.charge_to_mass_c_kg
    period = 2*pi/omega
    options = dict(max_step_s=period/24, planes=(plane,), stop_on=(plane, -1, 2), duration_s=2*period)
    magnet = UniformField(FieldSample(FieldStatus.VALID, magnetic_t=[0.,0.,1.]))
    with pytest.raises(ValueError, match="(?i)electric field"):
        tracing.trace_field(src, magnet, **options)
    result = tracing.trace_field(src, magnetic_field=magnet, **options)
    both = tracing.trace_field(src, field, magnetic_field=field, **options)
    assert result.observation.ends == both.observation.ends
    obs = result.observation
    assert obs.direction.tolist() == [-1, 1, -1]
    assert obs.crossing.tolist() == [1, 1, 2]
    assert obs.end_for(91).stop_s == pytest.approx(3e-6+1.5*period, abs=1e-15)
    assert obs.position_m[-1,1] == pytest.approx(-2000./omega, abs=1e-12)
    assert obs.velocity_m_s[-1] == pytest.approx([-1000., 0., 0.], abs=1e-7)


def test_electric_drive_and_same_basis():
    zero = 0.09e-6
    drive = RFDrive(70.0, 1.1e6, time_zero_s=zero)
    expected_times = zero + np.arange(4) / (4 * 1.1e6)
    assert drive.voltage_v(expected_times) == pytest.approx([0, 70, 0, -70], abs=1e-11)
    assert RFDrive(70.0, 1.1e6, time_zero_s=zero, waveform="cosine").voltage_v(zero) == 70
    assert drive.with_amplitude_v(100.0).voltage_v(expected_times[1]) == pytest.approx(100)
    assert StaticDrive(-5).voltage_v(expected_times).tolist() == [-5] * 4
    assert PulseDrive(4.0, 1.0, 2.0, -1.0).voltage_v([0, 1, 2]).tolist() == [-1, 3, -1]

    axes = tuple(np.array([-1.0, 1.0]) for _ in range(3))
    fixed = np.ones((2, 2, 2, 3))
    unit = np.zeros_like(fixed)
    mode = ("rf", "balanced")
    unit[..., 0] = 2
    basis = ResponseBasis((GridDomain("mode", axes, fixed, {mode: unit}),))
    for amplitude in (70.0, 100.0):
        sampled = basis.driven_by(DriveTable({mode: drive.with_amplitude_v(amplitude)}))
        result = sampled.sample([0, 0, 0], expected_times[1])
        assert result.electric_v_m == pytest.approx([1 + 2 * amplitude, 1, 1])


@pytest.mark.parametrize("amplitude,phase", [(70., 0.), (70., pi / 2), (100., 0.)])
def test_ideal_rf_with_independent_rk45(amplitude, phase):
    # Short benchmark using the original example radius, frequency, species and nominal 2 eV energy.
    # Compare analytical potential with independent second-order RK45 using separate rod geometry.
    radius, frequency, clock_zero = .004, 1.1e6, .07e-6
    circular = round_rods(2, radius, radius * 1.148, 0, .008)
    assert circular.electrodes[1].body.placement.translation_m[1] - circular.profile.radius_m == pytest.approx(radius)
    wave = RFDrive(amplitude, frequency, phase, clock_zero)
    field = MultipoleField(2, radius, 0, .008, wave)
    table = circular.group_drives("quad", wave, common_v=3., differential_v=2.)
    t = clock_zero + (.5*pi-phase)/(2*pi*frequency)
    assert table.voltages_v(t) == pytest.approx({("quad", "even"): 5+amplitude, ("quad", "odd"): 1-amplitude})
    zero = table.updated({("quad", "common"): StaticDrive(0.)})
    assert zero.wiring is table.wiring
    assert zero.voltages_v(t) == pytest.approx({("quad", "even"): 2+amplitude, ("quad", "odd"): -2-amplitude})
    assert field.sample([radius, 0, .002], t).status is FieldStatus.OUTSIDE
    mass, q = 100 * 1.66053906660e-27, 1.602176634e-19
    vz = sqrt(2 * 2.0 * q / mass)
    birth = [.29e-6, .64e-6]
    coordinates = [[.035e-3, -.012e-3, .0001], [radius * .99, 0, .0001]]
    velocities = [[1, -3, vz], [2000, 0, vz]]
    release = particles.ParticleRelease(
        species=physics.ion(100, 1), time_s=birth, particle_id=[17, 41], weight=[2, 1],
        position_m=coordinates, velocity_m_s=velocities,
    )
    plane = ObservationPlane.axial("exit", .0079, instance="ideal-rf", radius_m=.0036)
    point = np.array([.00031, -.00016, .002])
    time = .16e-6

    def quadratic_potential(position, absolute_time):
        wave = np.sin(2 * pi * frequency * (absolute_time - clock_zero) + phase)
        return amplitude * wave * ((position[0] / radius)**2 - (position[1] / radius)**2)

    delta = 1e-7
    expected_field = [
        -(quadratic_potential(point + vector, time) - quadratic_potential(point - vector, time))
        / (2 * delta)
        for vector in np.eye(3) * delta
    ]
    assert field.potential_v(point, time) == pytest.approx(quadratic_potential(point, time), abs=1e-12)
    assert field.electric_v_m(point, time) == pytest.approx(expected_field, abs=1e-7)
    outlet_time = birth[0] + (plane.z_m - coordinates[0][2]) / vz

    def derivative(absolute_time, state):
        x, vx, y, vy = state
        rate = 2 * q / mass / radius**2 * amplitude * np.sin(
            2 * pi * frequency * (absolute_time - clock_zero) + phase
        )
        return [vx, -rate * x, vy, rate * y]

    x, y, _ = coordinates[0]
    vx, vy, _ = velocities[0]
    reference = solve_ivp(derivative, (birth[0], outlet_time), [x, vx, y, vy],
                          method="RK45", max_step=1 / (128 * frequency), rtol=2e-12,
                          atol=[1e-16, 1e-10, 1e-16, 1e-10])
    assert reference.success
    ref_x, ref_vx, ref_y, ref_vy = reference.y[:, -1]
    def integrate(steps):
        flight = tracing.trace_field(release, field, planes=(plane,), stop_on=(plane.key, 1),
                                     duration_s=8e-6, max_step_s=wave.period_s/steps,
                                     boundaries=(Limit(field.faces[2], StopReason.APERTURE, Loss.APERTURE),))
        assert flight.tracks is None
        return flight.observation.select(plane=plane, direction=1)

    obs, fine = integrate(32), integrate(64)
    assert obs.particle_id.tolist() == [17]
    assert obs.direction.tolist() == [1]
    assert obs.plane_index.tolist() == [0]
    assert transmission(release, obs) == pytest.approx(2 / 3)
    assert obs.ends[0].reason is StopReason.PLANE and obs.ends[0].loss is None
    assert obs.ends[1].reason is StopReason.APERTURE and obs.ends[1].loss is Loss.APERTURE
    assert obs.time_s[0] == pytest.approx(outlet_time, abs=1e-12)
    assert obs.position_m[0] == pytest.approx([ref_x, ref_y, plane.z_m], abs=5e-10)
    assert obs.velocity_m_s[0] == pytest.approx([ref_vx, ref_vy, vz], abs=5e-4)
    assert obs.position_m == pytest.approx(fine.position_m, abs=5e-10)
    assert obs.velocity_m_s == pytest.approx(fine.velocity_m_s, abs=5e-4)


def test_absolute_pulses_sampled_supply_and_switches():
    from msdesign.fields.drive import Ramp, SampledDrive, Segments

    train = PulseDrive(3., .25, .75, -1., 1., 3)
    assert train.breaks_s == (.25, .75, 1.25, 1.75, 2.25, 2.75)
    for i, t in enumerate(train.breaks_s):
        expected = 2 if not i % 2 else -1
        assert train.voltage_v(np.nextafter(t, -np.inf)) != expected
        assert train.voltage_v(t) == train.voltage_v(np.nextafter(t, np.inf)) == expected
    assert train.voltage_v(3.5) == -1
    with pytest.raises(ValueError):
        replace(train, period_s=.5)
    y = np.array([0., .5, 1.])
    measured = SampledDrive([0., .5, 1.], y, 2., -2., 4., "linear", "reject", 2)
    y[:] = 0
    assert measured.breaks_s == (2., 2.5, 3., 3.5, 4.)
    assert measured.voltage_v([2., 2.25, 2.75, 3., 4.]).tolist() == [-2., -1., 1., -2., 2.]
    with pytest.raises(ValueError):
        measured.voltage_v(1.99)
    held = replace(measured, scale_v=None, interpolation="hold", outside="hold")
    assert held.voltage_v([1., 2.49, 2.5, 3., 5.]).tolist() == [-2., -2., -1.5, -2., -1.]
    assert replace(held, outside="zero").voltage_v(5.) == 0.
    with pytest.raises(ValueError):
        replace(held, time_s=[0, .5, .5])
    finite = Segments((2., 4.), (train, measured, StaticDrive(0)))
    assert finite.breaks_s == (.25, .75, 1.25, 1.75, 2., 2.5, 3., 3.5, 4.)
    assert finite.voltage_v([.5, 2., 2.75, 4., 5.]).tolist() == [2., -2., 1., 0., 0.]
    assert DriveTable({("gate", "out"): finite}).voltages_v(4.) == {("gate", "out"): 0.}
    with pytest.raises(ValueError):
        replace(finite, pieces=(train, finite, train))
    ramp = Ramp(1., 2., 0., 8., "cubic")
    assert ramp.voltage_v([0., 1., 1.25, 2., 3.]).tolist() == [0., 0., 1.25, 8., 8.]
    assert replace(ramp, shape="linear").voltage_v(1.25) == 2.


def test_integrated_chirp_phase_reset_and_relative_clock():
    from msdesign.fields.drive import Ramp, Sweep
    from msdesign.fields.timing import Timing

    key = ("section", "carrier")
    half = Timing(oscillator=key, cycles=.5)
    for f, ns in ((3.7e6, 135.135135135), (4e6, 125.)):
        rf = RFDrive.from_peak_to_peak(280, f, measurement="opposed_pair")
        assert rf == RFDrive.from_peak_to_peak(140, f, measurement="single")
        assert (half.after(.0055, {key: rf})-.0055)*1e9 == pytest.approx(ns, abs=1e-8)
    with pytest.raises(ValueError):
        Timing(oscillator=key, delay_s=1., cycles=1.)
    with pytest.raises(ValueError):
        half.after(0., {})
    rf = RFDrive(Ramp(0, 1, 0, 8, "linear"), Sweep(0., 1., 1., 3.))
    # Integral of 1+2t at t=.5 is .75 cycle, not one full cycle.
    assert rf.phase_at([-.5, 0, .5, 1, 2])/(2*pi) == pytest.approx([-.5, 0, .75, 2., 5.])
    assert rf.voltage_v(.5) == pytest.approx(-4.)
    assert Timing(oscillator=key, phase_rad=1.5*pi).after(0., {key: rf}) == pytest.approx(.5)
    for f in (Sweep(0., 1., 3., 1.), rf.frequency_hz):
        carrier = replace(rf, frequency_hz=f)
        for t in (-1., .2, .99, 2.):
            end = half.after(t, {key: carrier})
            assert carrier.phase_at(end)-carrier.phase_at(t) == pytest.approx(pi)
    gated = replace(rf, stop_s=.25)
    assert gated.voltage_v([.5, 1.]).tolist() == [0., 0.]
    assert gated.retuned(.5, 2, phase="continuous").voltage_v(.5) == pytest.approx(-4.)
    assert gated.retuned(.5, 2, phase="reset", phase_rad=pi/2).voltage_v(.5) == pytest.approx(4.)
    assert gated.retuned(.5, 2, phase="reference").phase_at(.5) == 2*pi
    phase = Timing(oscillator=key, phase_rad=0)
    rf = RFDrive(10, 3.7e6)
    exact = 11/rf.frequency_hz
    assert phase.after(exact, {key: rf}) == exact
    assert phase.after(np.nextafter(exact, np.inf), {key: rf}) == 12/rf.frequency_hz

    rods = round_rods(2, .004, .004, .001, .01)
    scan = rods.ratio_scan("filter", RFDrive(Ramp(0, 1, 0, 40, "linear"), 1), dc_per_peak=.2, common_v=3)
    assert scan.voltages_v(.25) == pytest.approx({("filter", "even"): 15, ("filter", "odd"): -9})
    assert scan.voltages_v(.75) == pytest.approx({("filter", "even"): -21, ("filter", "odd"): 27})
    assert Timing(oscillator=("filter", "rf"), cycles=.5).after(.25, scan.channels) == .75


def test_independent_inputs_generate_joint_settings_and_one_background():
    from msdesign.fields.wiring import Connection, Wiring

    u, v = ("a", "drive"), ("b", "drive")
    x, y = ("a", "rod"), ("b", "rod")
    rows = {x: Connection(10, {u: 1, v: 1}), y: Connection(10, {v: 1, u: -1})}
    table = DriveTable({u: PulseDrive(2, 1, 2, period_s=2, count=2), v: StaticDrive(3)}, Wiring(rows))
    base, windows = table.rectangular_basis()
    assert base == {x: 13., y: 13.}
    assert windows == {(1., 2.): {x: 2., y: -2.}, (3., 4.): {x: 2., y: -2.}}
    zero = {u: 0., v: 0.}
    baseline, settings = table.response_settings(zero, {u: 1., v: 2.})
    assert table.input_responses((x, y)) == (baseline, {u: {x: 1., y: -1.}, v: {x: 1., y: 1.}})
    with pytest.raises(ValueError):
        table.input_responses((x, x))
    assert baseline == {x: 10, y: 10} and settings == {u: {x: 11, y: 9}, v: {x: 12, y: 12}}
    # Independent reference field is 5 + 2*x - y. Full solves include the common 15.
    one = np.ones((2, 2, 2, 3))
    grid = GridDomain.from_endpoints("joint", ([0, 1],)*3, baseline_v=zero, baseline_v_m=15*one,
                                     endpoints_v={u: {u: 1, v: 0}, v: {u: 0, v: 2}},
                                     endpoints_v_m={u: 18*one, v: 17*one})
    modes = ResponseBasis((grid,), table.wiring)
    groups = ResponseBasis((GridDomain("full", ([0, 1],)*3, 5*one, {x: 2*one, y: -one}),))
    for basis in modes, groups:
        active = basis.driven_by(table)
        series = measure(active, np.full((4, 3), .2), np.arange(4), quantity="electric_v_m", condition="wired")
        expected = [active.sample([.2]*3, t).electric_v_m[0] for t in (0, 1, 2, 3)]
        assert expected == pytest.approx([18,24,18,24])
        np.testing.assert_array_equal(series.values[:, 0], expected)
    assert table.updated({v: StaticDrive(0)}).voltages_v(1.) == {x: 12, y: 8}
    assert table.voltages_v(1.) == {x: 15, y: 11}
    with pytest.raises(ValueError):
        modes.driven_by(replace(table, wiring=Wiring(rows | {x: Connection(0, {v: 1})})))
    for wrong in ({u: Connection(1, {v: 1})}, {x: Connection(0, {u: 1})}, {y: Connection(0, {x: 1})}):
        with pytest.raises(ValueError):
            replace(table, wiring=Wiring(wrong))


def test_fixed_rf_flux_prefix_cone_and_charge_state_scan():
    from msdesign.analysis.beam.population import mixture_weights
    from msdesign.components.multipole.source import disk_beam
    from msdesign.particles.distributions import uniform
    from msdesign.particles.sampling import sequence

    def beam(n):
        u = sequence(range(n), 5, method="halton", scramble_seed=23)
        return disk_beam(physics.ion(100, 1), range(1, n+1), u[:, :4], radius_m=.0005, z_m=-.0015,
                         half_angle_rad=pi/36, energy_j=2*physics.ELEMENTARY_CHARGE_C,
                         time_s=uniform(u[:, 4], 0., 1/1.1e6), cohort="A")

    full = beam(5000)
    for n in (100, 1000):
        full.batch(range(1, n+1)).require_same_births(beam(n))
    radius = np.hypot(*full.position_m[:, :2].T)
    assert np.mean(radius < .00025) == pytest.approx(.25, abs=.001)
    assert full.state_kind == "flux" and np.all((full.time_s >= 0) & (full.time_s < 1/1.1e6))
    v = np.linalg.norm(full.velocity_m_s, axis=1)
    np.testing.assert_allclose(.5*full.species.mass_kg*v**2, 2*physics.ELEMENTARY_CHARGE_C, rtol=1e-14)
    assert np.mean(full.velocity_m_s[:, 2]/v) == pytest.approx((1+np.cos(pi/36))/2, abs=1e-5)
    b = physics.ion(200, 2)
    fixed = full.with_species(b, keep="energy")
    assert np.shares_memory(fixed.position_m, full.position_m)
    np.testing.assert_allclose(fixed.velocity_m_s, full.velocity_m_s/np.sqrt(2))
    other = replace(full.with_species(b, keep="energy_per_charge"), cohort="B")
    np.testing.assert_array_equal(other.velocity_m_s, full.velocity_m_s)
    weights = mixture_weights([full, other], fractions={"A": .99, "B": .01})
    assert [w.sum() for w in weights.values()] == pytest.approx([.99, .01])
    for invalid in (full, replace(other, role="reference"), replace(other, state_kind="crossing"),
                    replace(other, weight_kind="count", weight_basis="calibration")):
        with pytest.raises(ValueError):
            mixture_weights([full, invalid], fractions={"A": .99, "B": .01})

