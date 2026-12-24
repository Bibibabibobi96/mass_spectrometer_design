"""One physical problem, multiple instances and numerical representations."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.assemblies.designs.coaxial_oa_tof.coaxial import coaxial_design
from msdesign.components.multipole import round_rods
from msdesign.fields.accuracy import FieldAccuracy, Refinement, Resolution
from msdesign.fields.coverage import Coverage, FieldWindow
from msdesign.geometry.curves import Arc, Line, Path
from msdesign.geometry.extent import Extent, corridor, sections
from msdesign.geometry.placement import Placement


def test_two_installed_quadrupoles_have_distinct_spatial_and_electrical_symmetries():
    from msdesign.assemblies.assembly import Assembly, Mount
    from msdesign.fields.drive import RFDrive, StaticDrive
    from msdesign.fields.symmetry import PotentialSymmetry
    from msdesign.fields.wiring import Wiring
    from msdesign.geometry.symmetry import Isometry

    q = round_rods(2, .002, .002296, 0., .005)
    turn = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    shared = ((("B", "rf"), ("A", "rf")),)
    pair = Assembly((Mount("A", q, Placement(translation_m=(.008, .008, .001))),
                     Mount("B", q, Placement(turn, (.008, .008, .008)))), shared=shared)
    geo = pair.layout("pair").electrode_geometry
    platform = ("B", "platform")
    wire = Wiring.join(q.wiring("A"), q.wiring("B").referenced_to(platform), shared=shared)
    domain = Extent((0, 0, 0), (.016, .016, .014))

    def check(relation, table, geometry=geo, outer="zero_charge"):
        return relation.check_vacuum_box(geometry, table, domain=domain, outer_boundary=outer).status

    half = q.half_turn(pair.instances["A"][1])
    quarter = PotentialSymmetry(Isometry(turn, (.016, 0., 0.)), -1)
    mirror = PotentialSymmetry(Isometry(np.diag([1, 1, -1]), (0., 0., .014)), -1, StaticDrive(10.))
    assert check(half, wire) == "confirmed"
    assert check(quarter, wire) == "broken"
    assert check(half, wire, outer="unknown") == "unproved"
    settings = wire.bind({key: StaticDrive(0.) for key in wire.inputs})
    for label in ("A", "B"):
        assert check(quarter, settings.updated({(label, "dc"): StaticDrive(10.)})) == "confirmed"
    elevated = settings.updated({platform: StaticDrive(10.)})
    assert check(mirror, elevated) == "confirmed"
    assert check(mirror, elevated.updated({("A", "dc"): StaticDrive(1.)})) == "broken"
    # A finite enclosure is not a periodic cell. A misplaced rod is not an ideal pair.
    shift = PotentialSymmetry(Isometry(np.eye(3), (0., 0., .007)), 1)
    assert check(shift, wire) == "broken"
    name, e = geo.members[0]
    moved = replace(e, body=e.body.placed(Placement(translation_m=(1.e-6, 0., 0.))))
    assert check(half, wire, replace(geo, members=((name, moved), *geo.members[1:]))) == "broken"
    carrier = settings.updated({("A", "rf"): RFDrive(30., 1e6)})
    periodic = PotentialSymmetry(Isometry(np.eye(3)), -1, shift_s=.5e-6)
    assert check(periodic, carrier) == "confirmed"
    assert check(periodic, carrier.updated({("A", "rf"): RFDrive(30., 1e6, stop_s=.6e-6)})) == "unproved"

    # The same two points are fixed by reflection. Raw Ez is unconstrained on this plane.
    points = [[.008, .008, .007], [.00825, .00815, .007]]
    v = np.array([5.002, 5.])
    raw = np.array([[11., -7., -2600.], [0., 0., -2550.]])
    target = dict(mapped_time_s=0., mapped_position_m=points,
                  mapped_potential_v=v, mapped_electric_v_m=raw)
    dv, de = mirror.residuals(0., points, v, raw, **target)
    assert dv == pytest.approx((.004, 0.))
    np.testing.assert_equal(de, [[22., -14., 0.], [0., 0., 0.]])
    assert raw[0, 2] == -2600.
    # Cancelling both transverse components cannot justify changing Ez on the axis.
    applied = [[0., 0., -2600.], [0., 0., -2590.]]
    error = half.fixed_point_force_residual_v_m(points[0], raw, applied)
    np.testing.assert_equal(error, [[0., 0., 0.], [0., 0., -40.]])
    with pytest.raises(ValueError, match="fixed probe"):
        half.fixed_point_force_residual_v_m(points[1], raw, applied)
    with pytest.raises(ValueError, match="involution"):
        quarter.fixed_point_force_residual_v_m(points[0], raw, applied)
    for wrong in (dict(mapped_time_s=.5e-6), dict(mapped_position_m=points[::-1])):
        with pytest.raises(ValueError, match="Mismatched"):
            mirror.residuals(0., points, v, raw, **(target | wrong))


def test_installed_bend_and_component_accuracy_follow_design():
    path = Path((Line((.01, -.02), (.01, 0.)), Arc((0., 0.), .01, 0., np.pi),
                 Line((-.01, 0.), (-.01, -.02))))
    pose = Placement([[0, 0, 1], [1, 0, 0], [0, 1, 0]], (.005, 0., 0.))
    options = dict(placement=pose, deflection_m=1e-5)
    boxes = corridor(path, radius_m=.001, **options)
    frames = list(sections(path, first_axis=(0., 0., 1.), **options))
    assert len(frames) == len(boxes)
    assert frames[-1][0] > .05
    assert np.allclose(frames[-1][2].rotation[:, 2], -frames[0][2].rotation[:, 2])
    assert np.allclose(frames[-1][2].rotation[:, 0], [1., 0., 0.])
    assert not any(b.contains(pose.position([0., 0., 0.])) for b in boxes)
    for x, y in path.segments[1].position_m(np.linspace(0., 1., 300)):
        assert any(b.contains(pose.position([x, y, .001])) for b in boxes)
    rods = round_rods(2, .002, .001, 0., .01)
    def local(q):
        return q.refinements(divisions=4, fringe_m=.001)[0].placed(pose, instance="Q2")
    first = local(rods)
    smaller = local(rods.with_aperture(.001, keep="ratio"))
    assert smaller.target.spacing_m[0] == first.target.spacing_m[0]/2
    assert first.region.encloses(smaller.region)
    overall = Resolution.isotropic(.001)
    assert FieldAccuracy(overall).refinements == ()
    instrument = coaxial_design(oa_placement=pose)
    spec = instrument.accuracy(overall, oa_divisions=10, fringe_m=.0001, drift=overall, mirror_divisions=2)
    assert len(spec.refinements) == 5
    assert spec.at(pose.position([0., 0., .002]))[-1].spacing_m[0] <= .001
    assert spec.refinements[-1].region.contains(pose.position([0., 0., .05]))


def test_joint_windows_coplanar_overlap_and_anisotropy():
    domain = Extent((-1.,)*3, (1.,)*3)
    left = Extent(domain.low_m, (0., 1., 1.))
    right = Extent((0., -1., -1.), domain.high_m)
    a = FieldWindow("joint", "a", domain, domain, left, (.1,)*3)
    b = replace(a, source="b", active=right)
    coverage = Coverage(domain, (b, a))
    assert [coverage.source_at((x, 0., 0.)) for x in (-.001, 0., .001)] == ["a", "a", "b"]
    with pytest.raises(ValueError, match="(?i)Incomparable"):
        Coverage(domain, (a, replace(b, spacing_m=(.05, .2, .1))))
    cross = replace(b, active=Extent((-.2, -1., -1.), domain.high_m), spacing_m=(.05,)*3)
    c = Coverage(domain, (cross, a))
    assert c.source_at((-.1, 0., 0.)) == "b"
    req = Refinement(("pair", "gap"), right, Resolution((.05, .1, .2)))
    spec = FieldAccuracy(Resolution.isotropic(.1), (req,))
    assert spec.at((0.,)*3) == (Resolution((.05, .1, .1)),)
    c.require(spec)
    Coverage(domain, (a, replace(cross, spacing_m=(.05, .1, .1)))).require(spec)
    with pytest.raises(ValueError, match="(?i)resolution"):
        coverage.require(spec)
    other = replace(req, target=Resolution.isotropic(.04, quantity="surface"))
    parallel = replace(spec, refinements=(other, req))
    assert len(parallel.at((0.,)*3)) == 2
    with pytest.raises(ValueError, match="(?i)surface"):
        c.require(parallel)


def test_continuous_replay_through_reversed_instances_and_refinement():
    from msdesign.analysis.beam.passage import passage
    from msdesign.analysis.motion.footprint import swept_cells
    from msdesign.compute.refinement import refine_flights
    from msdesign.compute.replay import ReplayBasis, ReplayPass
    from msdesign.fields.drive import StaticDrive
    from msdesign.fields.response import GridDomain, ResponseBasis
    from msdesign.fields.timing import Action, Control, Trigger, switched
    from msdesign.fields.wiring import DriveTable
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion
    from msdesign.tracing import trace_field
    from msdesign.tracing.motion import PrefixCheck

    source = ParticleRelease(ion(100, 1), [17, 29], [1., 3.], [0., 0.],
                             [[0., 0., -.003], [0., 0., .003]], [[0., 0., 1000.], [0., 0., -1000.]])
    planes = tuple(ObservationPlane.axial("gate", z, name) for name, z in (("A", -.001), ("B", .001)))
    key = ("A", "push")
    initial = FieldAccuracy(Resolution.isotropic(.002))
    limits = PrefixCheck(source, [(17, .5e-6), (29, .5e-6)], 1e-14, 1e-9)
    calls = []

    def resolve(controls):
        return switched(DriveTable({key: StaticDrive(0.)}), controls,
                        waveforms={(key, c.first_effect_s): StaticDrive(1.) for c in controls})

    def prepare(spec):
        h = spec.overall.spacing_m[0]
        axis = np.linspace(-.006, .006, round(.012/h)+1)
        field = np.zeros((2, 2, len(axis), 3))
        domain = GridDomain("joint", ([-.002, .002],)*2+(axis,), field, {key: field+[0., 0., 1.]})
        basis = ReplayBasis("lab", "fixed", str(h), None)

        def trace(original, *, controls):
            assert source is original
            drives = resolve(controls)
            calls.append((h, None if not controls else controls[0].first_effect_s))
            data = trace_field(source, ResponseBasis((domain,)).driven_by(drives), planes=planes,
                               duration_s=6e-6, max_step_s=.25e-6,
                               sample_times_s={pid: [.5e-6, 3e-6] for pid in source.particle_id})
            prefix = [(t.particle_id, t.state_at(.5e-6)) for t in data.tracks]
            return ReplayPass(source, basis, controls, prefix, observation=data.observation,
                              drives=drives, tracks=data.tracks)
        return basis, trace

    def decide(first):
        # Two different quantizations of the same measured crossing force a frozen-control arm.
        hit, = first.observation.select(plane=planes[0], direction=1, crossing=1).time_s
        t = round(hit + (0. if first.basis.field_coverage == "0.002" else .5e-6), 11)
        return Control(Trigger("retrospective", hit, 3e-6), (Action(key, t, t),))

    def propose(result):
        support = swept_cells(source, result.tracks, origin_m=(0.,)*3, cell_m=.001,
                              acceleration_bound_m_s2=1e6, margin_m=.00005, max_cells=128)
        assert support.population.weight == 4 and support.cells >= 24
        assert any(Extent(*bounds).contains((0., 0., 0.)) for bounds in support.bounds_m)
        spec = FieldAccuracy(Resolution.isotropic(.001))
        args = ("pair", "return"), support.bounds_m, Resolution.isotropic(.0005)
        refined = spec.including(*args)
        assert refined == refined.including(*args)
        return refined, True

    def compare(previous, fixed, new):
        assert previous.controls == fixed.controls != new.controls
        for a, b in zip(previous.tracks, fixed.tracks):
            np.testing.assert_allclose(a.position_m, b.position_m, atol=1e-14)
        return "changed"

    args = dict(prepare=prepare, propose=propose, decisions=(decide,), check=limits,
                resolve_drives=resolve, compare=compare)
    result = refine_flights(source, initial, max_rounds=2, **args)
    assert result.reason == "cycle"
    assert calls == [(.002, None), (.002, 2e-6), (.001, None), (.001, 2.5e-6), (.001, 2e-6)]
    # Different observations can still quantize to the same hardware waveform.
    def rounded(first):
        chosen = decide(first)
        available = 4e-6 if first.basis.field_coverage == "0.001" else 3e-6
        return replace(chosen, trigger=replace(chosen.trigger, available_s=available),
                       actions=(Action(key, 2e-6, 2e-6),))

    def unchanged(old, fixed, new):
        assert old.controls != new.controls and old.drives == new.drives and fixed is new
        return "stable"

    calls.clear()
    shared = args | dict(decisions=(rounded,), compare=unchanged)
    assert refine_flights(source, initial, max_rounds=2, **shared).reason == "converged"
    assert calls == [(.002, None), (.002, 2e-6), (.001, None), (.001, 2e-6)]
    obs = result.flight.observation
    assert passage(obs, plane=("C", "gate"), direction=1, crossing=1) is None
    for plane in planes:
        report = passage(obs, plane=plane.key, direction=-1, crossing=1).totals()
        assert report.passed.weight == 3 and report.pending.weight == 1
        assert passage(obs, plane=plane.key, direction=1, crossing=2).totals().pending.count == 2
    assert refine_flights(source, initial, max_rounds=1, **args).reason == "budget"
    with pytest.raises(ValueError, match="(?i)relax"):
        refine_flights(source, initial, max_rounds=2, **(args | dict(
            propose=lambda f: (FieldAccuracy(Resolution.isotropic(.01)), False))))
    steady = args | dict(decisions=(), compare=lambda a, b, c: "stable")
    assert refine_flights(source, initial, max_rounds=2, **steady).reason == "converged"
    assert refine_flights(source, initial, max_rounds=2, **(steady | dict(
        propose=lambda f: (None, True)))).reason == "unverified"
    with pytest.raises(ValueError, match="(?i)effective drives"):
        result.flight.require(source, result.flight.basis, result.flight.controls, drives=resolve(()))


def test_nested_mounts_align_once_and_expose_only_local_public_inputs():
    from msdesign.adapters.comsol.geometry import projection
    from msdesign.assemblies.assembly import Assembly, Mount
    from msdesign.fields.drive import RFDrive, StaticDrive
    from msdesign.fields.wiring import PhaseLock
    from msdesign.geometry.placement import align

    q = round_rods(2, .002, .001, -.003, .007)
    b = align(q.frames["entrance"], q.frames["exit"], gap_m=.002, roll_rad=np.pi/2)
    a_rf, b_rf = ("a", "rf"), ("b", "rf")
    mounts = (Mount("a", q), Mount("b", q, b))
    pair = Assembly(mounts, shared=((b_rf, a_rf),))
    parent = Placement([[0, 0, 1], [1, 0, 0], [0, 1, 0]], (.005, 0., 0.))
    device = Assembly((Mount("left", pair, parent), Mount("right", pair)))
    from msdesign.assemblies.assembly import Alignment
    branch = Assembly((Mount("left", pair), Mount("right", pair, Alignment("left", "a/exit", "b/entrance"))),
                      locks=(PhaseLock(("left/a", "rf"), ("right/a", "rf")),), platform=("left/a", "rack"))
    changed = branch.renamed("left/a", "guide").renamed("right/b", "exit")
    assert changed.frame("right/exit", "entrance") == branch.frame("right/b", "entrance")
    target, actual = changed.frame("left", "guide/exit"), changed.frame("right", "exit/entrance")
    assert actual == changed.frame("right/exit", "entrance")
    assert np.array_equal(actual.rotation, target.rotation)
    np.testing.assert_array_max_ulp(actual.translation_m, target.translation_m, maxulp=2)
    assert changed.wiring().locks[0].reference == ("left/guide", "rf")
    assert changed.wiring().rows["left/b", "odd"].gains["left/guide", "rf"] == -1
    assert changed.platform == ("left/guide", "rack")
    assert branch.extract("left") is branch.extract("right") is pair
    layout = device.layout("instrument", planes=True)
    assert len(layout.electrode_geometry.members) == 16 and len(layout.planes) == 8
    config, _ = projection(layout.electrode_geometry)
    assert len({config[f"b{i}.name"] for i in range(16)}) == 16
    assert len({config[f"b{i}.group"] for i in range(16)}) == 8
    from msdesign.geometry.electrodes import require_axial_half_turn
    with pytest.raises(ValueError, match="tilted"):
        require_axial_half_turn(layout.electrode_geometry, center_xy_m=(0., 0.))
    center = (.008, .008)
    installed = Assembly((Mount("pair", pair, Placement(translation_m=(*center, 0.))),))
    geometry = installed.layout("laboratory").electrode_geometry
    require_axial_half_turn(geometry, center_xy_m=center)
    with pytest.raises(ValueError, match="domain axis"):
        require_axial_half_turn(geometry, center_xy_m=(np.nextafter(.008, 1.), .008))
    assert device.instances["left/b"][0] is device.instances["right/b"][0] is q
    frame = device.frame("left/b", "entrance")
    assert frame.translation_m == pytest.approx((.014, 0., 0.))
    assert frame.rotation[:, 0] == pytest.approx(parent.vector([0., 1., 0.]))
    assert layout.instance("left/b").placement == parent.compose(b)
    r, = device.refinements("left/b", divisions=4, fringe_m=.001)
    assert r.owner == ("left/b", "rods") and r.region.contains(frame.translation_m)
    assert replace(device, mounts=device.mounts[::-1]).instances == device.instances
    assert len(device.wiring().inputs) == 6
    with pytest.raises(ValueError, match="exposed"):
        replace(device, shared=((("right/b", "rf"), ("left/a", "rf")),)).wiring()
    with pytest.raises(ValueError, match="Duplicate"):
        Assembly((mounts[0], mounts[0]))
    with pytest.raises(ValueError, match="local name"):
        Mount("a/b", q)

    locked = Assembly(mounts, locks=(PhaseLock(a_rf, b_rf, np.pi),)).wiring()
    # Neither row has its DC supply yet. Invalid carriers must still fail.
    assert locked.preview({a_rf: RFDrive(10, 1e6)}) is None
    with pytest.raises(ValueError, match="locked"):
        locked.preview({a_rf: StaticDrive(0)})
    with pytest.raises(ValueError, match="lock"):
        locked.preview({a_rf: RFDrive(10, 1e6), b_rf: RFDrive(20, 2e6, np.pi)})
    signals = dict.fromkeys(locked.inputs, StaticDrive(0))
    table = locked.bind(signals | {a_rf: RFDrive(10, 1e6), b_rf: RFDrive(20, 1e6, np.pi)})
    assert table.voltages_v(.25e-6)["b", "even"] == pytest.approx(-20)
    with pytest.raises(ValueError, match="lock"):
        table.updated({a_rf: RFDrive(10, 2e6)})
    with pytest.raises(ValueError, match="lock"):
        table.updated({a_rf: RFDrive(10, 1e6, waveform="cosine")})


def test_local_wiring_and_platform_reference_preserve_distinct_equal_groups():
    from dataclasses import dataclass
    from msdesign.assemblies.assembly import Assembly, Mount
    from msdesign.fields.drive import StaticDrive
    from msdesign.fields.wiring import Wiring

    @dataclass(frozen=True)
    class Miswired:
        def wiring(self, instance):
            return Wiring.direct("elsewhere", ("ring",))

    with pytest.raises(ValueError, match="local to installed instance"):
        Assembly((Mount("lens", Miswired()),)).wiring()
    lens = Wiring.direct("lens", ("left", "middle", "right"))
    platform = ("platform", "offset")
    fixed = lens.referenced_to(platform)
    point = fixed.bind(dict.fromkeys(lens.inputs, StaticDrive(0)) | {platform: StaticDrive(12)})
    changed = point.updated({("lens", "middle"): StaticDrive(3)})
    assert point.voltages_v(0) == dict.fromkeys(lens.inputs, 12.)
    assert changed.voltages_v(0) == point.voltages_v(0) | {("lens", "middle"): 15.}
    assert changed.for_groups([("lens", "middle")]).voltages_v(0) == {("lens", "middle"): 15.}
    with pytest.raises(ValueError, match="distinct"):
        fixed.referenced_to(platform)


def test_dual_quadrupole_three_inputs_two_exact_modes_one_joint_field():
    from msdesign.assemblies.assembly import Assembly, Mount
    from msdesign.fields.drive import RFDrive, StaticDrive
    from msdesign.fields.response import GridDomain, ResponseBasis
    from msdesign.fields.wiring import Connection, Wiring
    from msdesign.adapters.comsol.voltages import voltage_settings as fem
    from msdesign.adapters.simion.voltages import voltage_settings as pa

    q = round_rods(2, .002, .001, 0., .01)
    rf, da, db = ("a", "rf"), ("a", "dc"), ("b", "dc")
    shared = ((("b", "rf"), rf),)
    pair = Assembly((Mount("a", q), Mount("b", q, Placement(translation_m=(0., 0., .012)))), shared)
    fixed = pair.wiring()
    signals = {rf: RFDrive(100, 1e6), da: StaticDrive(5), db: StaticDrive(-3)}
    table = fixed.bind(signals)
    assert table.wiring is fixed
    assert len(pair.layout("pair").electrode_geometry.members) == 8
    assert set(table.groups) == {("a", "even"), ("a", "odd"), ("b", "even"), ("b", "odd")}
    t = .25e-6
    expected = {("a", "even"): 105., ("a", "odd"): -105., ("b", "even"): 97., ("b", "odd"): -97.}
    assert table.voltages_v(t) == pytest.approx(expected)
    off = table.updated({rf: StaticDrive(0)})
    assert off.wiring is fixed and off.voltages_v(t)["a", "even"] == 5
    with pytest.raises(ValueError, match="inputs differ"):
        fixed.bind(signals | {("b", "rf"): signals[rf]})
    with pytest.raises(ValueError, match="waveform"):
        fixed.bind(signals | {db: None})

    spatial, maps = zip(*(q.balanced_response(name) for name in "ab"))
    modes, project = Wiring.join(*spatial), Wiring.join(*maps, shared=shared)
    one = np.ones((2, 2, 2, 3))
    # Independent joint reference E = 7 + 2*Ax - Ay + 5*Bx + By.
    weights = dict(zip(sorted(expected), (2., -1., 5., 1.)))
    unit = {("a", "balanced"): 3*one, ("b", "balanced"): 4*one}
    basis = ResponseBasis((GridDomain("joint", ([0., 1.],)*3, 7*one, unit),), modes)
    for trial in (table, off, table.updated({db: StaticDrive(1.)})):
        values = trial.voltages_v(t)
        direct = 7 + sum(weights[k]*v for k, v in values.items())
        actual = basis.driven_by(trial, projection=project).sample([.5]*3, t)
        assert actual.electric_v_m == pytest.approx([direct]*3)
    # Null the measured residual with one independent supply. Preserve the shared RF.
    from msdesign.fields.query import measure
    def observed(trial):
        return measure(basis.driven_by(trial, projection=project), [.5]*3, t,
                       quantity="electric_v_m", condition="trim").values
    before = observed(table)
    response = observed(table.updated({db: StaticDrive(-2.)}))-before
    corrected = table.updated({db: StaticDrive(-3.-before[0]/response[0])})
    assert corrected.channels[rf] is signals[rf]
    np.testing.assert_allclose(observed(corrected), 0., atol=1e-12)
    np.testing.assert_array_equal(observed(table), before)
    # A local platform shifts both B rods without moving the A reference.
    platform = ("b", "platform")
    wired = Wiring.join(q.wiring("a"), q.wiring("b").referenced_to(platform), shared=shared)
    raised = wired.bind(signals | {platform: StaticDrive(10)})
    assert raised.voltages_v(t) == expected | {("b", "even"): 107., ("b", "odd"): -87.}
    with pytest.raises(ValueError, match="full wiring"):
        basis.driven_by(raised, projection=project)
    complete = Wiring.join(spatial[0], spatial[1].referenced_to(platform))
    mapping = Wiring.join(project, Wiring.direct("b", ["platform"]))
    grid = GridDomain("joint", ([0., 1.],)*3, 7*one, unit | {platform: 6*one})
    field = ResponseBasis((grid,), complete).driven_by(raised, projection=mapping)
    assert field.sample([.5]*3, t).electric_v_m == pytest.approx([7 + 3*105 + 4*97 + 6*10]*3)
    trim = ("a", "trim")
    extra = Connection(0, {da: 1, rf: 1, trim: 1e-19})
    corrected = Wiring(fixed.rows | {("a", "even"): extra}).bind(signals | {trim: StaticDrive(0)})
    with pytest.raises(ValueError, match="full wiring"):
        basis.driven_by(corrected, projection=project)
    groups = {k: i for i, k in enumerate(reversed(expected), 1)}
    workbench = pa(table, groups, display_s=t)
    model = fem(table, {k: f"pot{i}" for k, i in groups.items()}, epoch_s=0.)
    assert tuple(workbench.inputs) == tuple(model.inputs) == table.input_order(groups) == (rf, db, da)
    assert workbench.fast_adjust_v == pytest.approx({groups[k]: v for k, v in expected.items()})
    assert len(model.potentials) == 4
    for key in signals:
        assert workbench.inputs[key] == "_" + model.inputs[key]
        assert model.inputs[key].endswith("_".join(key))
    assert not any(name.startswith("ms_b") for name in model.parameters)
    # A nested path and a flat identifier must not alias in either formula language.
    left, right = ("a/b", "dc"), ("a_b", "dc")
    original = Wiring.join(Wiring.direct("a/b", ("dc",)), Wiring.direct("a_b", ("dc",)))
    table = original.bind({left: signals[rf], right: signals[rf]})
    for settings in (pa(table, {left: 1, right: 2}, display_s=0.),
                     fem(table, {left: "pot1", right: "pot2"}, epoch_s=0.)):
        assert settings.inputs[left] != settings.inputs[right]
        assert all(name.endswith("a_b_dc") for name in settings.inputs.values())
    # A DC-only group in Fast Adjust must not renumber the remaining dynamic channel.
    table = table.updated({right: StaticDrive(2.)})
    workbench = pa(table, {left: 2, right: 1}, display_s=0.)
    model = fem(table, {right: "pot1", left: "pot2"}, epoch_s=0.)
    assert dict(workbench.inputs) == {left: "_" + model.inputs[left]}
    assert tuple(model.inputs) == (right, left)
