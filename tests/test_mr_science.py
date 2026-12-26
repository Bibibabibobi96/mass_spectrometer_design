import math
from dataclasses import replace

import numpy as np
import pytest

from msdesign.tracing.motion import SampledTrack
from msdesign.tracing.terminal import StopReason, TrackEnd

from msdesign.geometry.curves import BSplineCurve, Polynomial
from msdesign.geometry.placement import scale_points
from msdesign.geometry.shapes import ObservationPlane
from msdesign.geometry.solids import Box
from msdesign.physics import ion
from msdesign.assemblies.models import isochronous_drift as drift, mirror_period, return_phase
from msdesign.assemblies.models.prism_injection import measure_prism_handoff
from msdesign.components.collector.collector import PlanarCollector
from msdesign.components.ion_mirror import reflection
from msdesign.compute.dual_stripe_mr_tof import tuning as proposals
from msdesign.components.ion_mirror.planar_gridless import PlanarGridlessMirror, Plate
from msdesign.components.stripe_corrector import StripeCorrector
from msdesign.components.electrostatic_prism import RightAnglePrism, required_barrier_v, exit_angle_rad
from msdesign.physics.interfaces import potential_step
from research.compact_mr import geometry


def test_same_mirror_drift_peaks_preserve_all_instantaneous_reversals():
    t = np.linspace(-.1, 9.1, 921)
    z = np.cos(np.pi*t)
    # A reversible ripple changes the sign of vy several times near the summit.
    y = -(t-4.3)**2 + .75*z
    vz = -np.pi*np.sin(np.pi*t)
    cols = lambda y, z: np.column_stack((0*t, y, z))
    track = SampledTrack(t, cols(y, z), cols(-2*(t-4.3)+.75*vz, vz),
                         TrackEnd(1, StopReason.DURATION, complete=True))
    gate = dict(target_k=4.5, after_time_s=t[0], mirror_regions_m=((-1.1, -.9), (.9, 1.1)))
    path = return_phase.fast_pass(track, **gate, first_side=1)
    assert len(path.slow_turns) > 1
    assert [s.time_s for s in path.mirror_peaks()] == pytest.approx([4., 5.])
    with pytest.raises(ValueError, match="turn"):
        path.stripe_phase()
    for changed in (path.turns[:5], path.turns[:6], (*path.turns[:6], path.turns[4], *path.turns[7:])):
        with pytest.raises(ValueError):
            replace(path, turns=changed).mirror_peaks()


def test_similarity_scales_the_mirror_turn_clock_and_stripe_shape():
    species = ion(mass_u=100, charge_state=1)
    speed = 18000.
    energy = speed**2/(2*species.charge_to_mass_c_kg)
    def visit(step, volts, w):
        return reflection.reflect(species, distance_m=np.arange(len(volts))*step,
                                  potential_v=volts, energy_v=w, order=2)

    initial = visit(.1, [0, -30, 600], energy)
    compact = visit(.06, [0, -30, 600], energy)
    assert compact.turn_m == pytest.approx(.6 * initial.turn_m)
    assert compact.round_trip_s == pytest.approx(.6 * initial.round_trip_s)
    assert compact.return_velocity_m_s == initial.return_velocity_m_s == pytest.approx(-speed)
    assert compact.energy_v == initial.energy_v == energy

    edge = visit(.1, (0., 100., 110.), 100.)
    assert edge.turn_m == .1 and edge.status == "grid_turn"
    assert edge.branch_v is None and len(edge.round_trip_s) == 1
    for profile in [(0., 100.), (0., 100., 100.), (0., 100., 90.)]:
        assert visit(.1, profile, 100.).round_trip_s is None

    points = [[0, .03], [.1, .04], [.2, .08], [.3, .04]]
    edge = BSplineCurve(knots=[0, 0, 0, 0, 1, 1, 1, 1], control_points_m=points, degree=np.int32(3))
    points[1][1] = .08
    assert edge.control_points_m[1] == (.1, .04)
    # A cubic Bézier segment at t=1/2 has weights (1, 3, 3, 1)/8.
    np.testing.assert_allclose(edge.position_m([0., .5, 1.]), [[0, .03], [.15, .05375], [.3, .04]])
    changed = replace(edge, control_points_m=points)
    assert changed.position_m(.5)[1] == pytest.approx(.06875)
    with pytest.raises(ValueError):
        replace(edge, knots=(0., 1.))
    with pytest.raises(ValueError, match="(?i)domain"):
        edge.position_m([0., 1.001])
    line = BSplineCurve(degree=1, knots=[2, 2, 3, 5, 5],
                        control_points_m=[(0, 0, 0), (1, 0, 0), (1, 0, 2)])
    np.testing.assert_allclose(line.reversed().position_m(3.), line.position_m(4.))
    np.testing.assert_allclose(line.position_m(4.), [1., 0., 1.])
    with pytest.raises(ValueError, match="(?i)continuous"):
        replace(line, knots=[2, 2, 3, 3, 5, 5], control_points_m=line.control_points_m + ((1, 1, 2),))
    compact_edge = edge.scaled(.6)
    assert compact_edge.knots == edge.knots
    np.testing.assert_allclose(compact_edge.position_m(.3), .6 * edge.position_m(.3))
    graph = Polynomial((1., 2., 3., 4.), -.2, .3)
    x = np.linspace(-.2, .3, 11)
    np.testing.assert_allclose(graph.position_m(x), graph.as_bspline().position_m(x), atol=1e-14)
    assert graph.scaled(.6).coefficients == pytest.approx(
        (.6, 2., 5., 4. / .36))
    assert scale_points([[1, 2, 6]], factor=.6, origin_m=(1, 1, 1)) == pytest.approx(
        np.array([[1., 1.6, 4.]]))


def test_stripe_uses_named_edges_and_changes_only_the_requested_branch(tmp_path):
    def curve(height):
        return dict(basis="cubic_bspline", order=4, knots=[2]*4 + [5]*4,
                    control_points_yz_mm=[(y, height) for y in (0, 10, 20, 30)])

    first = dict(lower_edge=curve(10), upper_edge=dict(basis="constant_z", z_mm=22))
    second = dict(lower_edge=curve(2), upper_edge=curve(8))
    record = dict(coordinate_system=dict(frame_id="astral.xyz.reflection_z.drift_y.transverse_x.v2"),
                  mirror=dict(length_y_mm=600, half_separation_mm=104.5, centre_y_mm=158,
                              inner_face_z_mm=102, outer_width_x_mm=125,
                              grounded_inner_shield=dict(thickness_z_mm=5, slot_width_x_mm=4, slot_length_y_mm=580),
                              outer_e_closure=dict(thickness_z_mm=5),
                              beam_slot=dict(length_y_mm=580), beam_slot_width_mm=30,
                              electrode_thicknesses_mm=[55, 57, 27, 25, 29], inter_electrode_gaps_mm=[5]*4),
                  dual_stripe_l0=dict(manufactured_design_abs_drift_length_L_mm=30),
                  dual_stripe=dict(theory_profile=dict(set_1=first, set_2=second)))
    mr = geometry.from_physical_model(record)
    edge = mr.outer.lower
    assert edge.parameter_range == (2., 5.)
    controls = list(edge.control_points_m)
    controls[1] = (.01, .014)
    changed = replace(edge, control_points_m=controls)
    variant = replace(mr, outer=replace(mr.outer, lower=changed))
    assert variant.widths_m(.015) == pytest.approx((.021, .012))
    assert variant.scaled(.6).widths_m(.009) == pytest.approx((.0126, .0072))
    assert mr.widths_m(.015) == pytest.approx((.024, .012))
    assert mr.outer.width_m(.015) == pytest.approx(.012)
    from msdesign.assemblies.assembly import geometry_only
    from msdesign.model_io import open_model, save_model

    record["dual_stripe"].update(y_span_mm=(-2., 30.), thickness_x_mm=24., beam_slot_width_mm=4.)
    record["dual_stripe"]["theory_profile"]["active_y_span_mm"] = (0., 30.)
    record["prisms"] = dict(electrodes=[dict(x_bands_mm=((-12, -2), (2, 12)), station="entry",
                                             polygons_yz_mm=[(-4, 0, -24, -20, -24, 20)]*2)])
    pair = geometry.editable_analyzer(record, start_bridge_m=.002, end_bridge_m=.005, share_mirror_supplies=True)
    file = tmp_path / "paired.msd.json"
    save_model(file, pair)
    original = open_model(file)
    design = original.extract("analyzer")
    changed_side = design.edit_plate("positive", "b", slot_m=(.031, .58))
    revised = original.with_part("analyzer", replace(changed_side, common_opening_m=.005))
    assert revised.extract("analyzer/positive").plates[2][1].slot_m == (.031, .58)
    assert revised.extract("analyzer/negative") == original.extract("analyzer/positive")
    assert revised.extract("analyzer").optics.inner == mr.inner
    for key in ("outer", "inner", "outer_opposite", "inner_opposite"):
        plate = revised.extract("analyzer/" + key)
        assert plate.gap_m == .005 and plate.plate_thickness_m == .0095
        assert (plate.start_bridge_m, plate.end_bridge_m, plate.extend_start_m) == (.002, .005, .002)
    longer = replace(design.outer, extend_start_m=.004, extend_end_m=.007)
    extended = replace(design, outer=longer, inner=longer)
    for y in (-.001, .031):
        assert extended.widths_m(y) == pytest.approx((.024, .012))
    for y in (-.003, .033):
        with pytest.raises(ValueError, match="bridge"):
            extended.widths_m(y)
    save_model(file, geometry_only(revised))
    mechanical = open_model(file)
    assert mechanical.solids("mr") == revised.solids("mr")
    assert mechanical.extract("analyzer/negative").groups is None
    with pytest.raises(ValueError, match="Missing"):
        mechanical.wiring()
    assert revised.wiring().inputs == original.wiring().inputs
    assert original.extract("analyzer/positive") is original.extract("analyzer/negative")
    for sign in (-1, 1):
        particle = ion(100., sign)
        delay = mr.outer.transit_delay_s(.015, species=particle, energy_v=100., delta_v=-21.*sign)
        assert delay == pytest.approx(.012*(1/11-1/10)/math.sqrt(2*abs(particle.charge_to_mass_c_kg)))
    assert replace(mr.outer, lower=changed.reversed()).width_m(.01) == pytest.approx(variant.outer.width_m(.01))
    with pytest.raises(ValueError, match="separate"):
        replace(mr, inner=mr.outer)
    controls[1] = (.025, .014)
    with pytest.raises(ValueError, match="(?i)monotonic"):
        replace(mr.outer, lower=replace(edge, control_points_m=controls))
    first["lower_edge"] = dict(basis="polyline", samples=[(0, 10), (30, 10)])
    with pytest.raises(ValueError, match="(?i)cubic"):
        geometry.from_physical_model(record)

    outer = StripeCorrector(mr.outer, .004, .010, .002, .005)
    inner = StripeCorrector(mr.inner, .004, .010)
    assert len(outer.electrodes) == 1 and len(inner.electrodes) == 2
    with pytest.raises(ValueError, match="bridge"):
        replace(outer, start_bridge_m=.029)
    assembly = mr.build_assembly(outer=outer, inner=inner, share_mirror_supplies=True)
    installed = assembly.layout("test", planes=True)
    assert [plane.key for plane in installed.planes] == [("positive", "entrance"), ("negative", "entrance")]
    layout = installed.electrode_geometry
    assert len(layout.members) == 2*7 + 2 + 4
    starts = [part.body.bounds_m[0][2] for key, part in layout.members if key == "positive"]
    assert starts == pytest.approx([.102, .107, .167, .229, .261, .291, .320])
    assert assembly.frame("negative", "entrance").translation_m == pytest.approx((0., .158, -.102))
    shifted = mr.mirror.with_plate(mr.mirror.plates[0][0], offset_m=(.001, -.002))
    moved = mr.build_assembly(outer=outer, inner=inner, share_mirror_supplies=True, negative=shifted)
    assert moved.frame("negative", "front") == assembly.frame("negative", "front")
    assert moved.frame("negative", "entrance") == moved.layout("test", planes=True).planes[1].placement
    assert moved.frame("negative", "entrance") != moved.frame("negative", "front")
    wiring = assembly.wiring()
    assert len(wiring.inputs) == 6 and wiring.rows["negative", "A"].gains == {}
    assert wiring.rows["negative", "E"].gains == {("positive", "E"): 1.}
    assert wiring.rows["outer_opposite", "bias"].gains == {("outer", "bias"): 1.}
    assert len(mr.build_assembly(outer=outer, inner=inner, share_mirror_supplies=False).wiring().inputs) == 10
    with pytest.raises(ValueError, match="share"):
        PlanarGridlessMirror((("a", Plate(.1, .2, .01, (.01, .1))), ("b", Plate(.1, .2, .01))),
                             (0.,), (("a", "A"), ("b", "B")))


def test_stripe_clearance_over_the_full_profile_and_flat_extensions():
    from msdesign.assemblies.designs.dual_stripe_mr_tof.geometry import AnalyzerDesign, DualStripeAnalyzer, StripeCut
    from msdesign.components.stripe_corrector import NormalizedProfile, StripeProfile
    from msdesign.geometry.stack import AffineLength

    def edge(*zs, length=.08):
        return BSplineCurve(degree=len(zs)-1, knots=(0.,)*len(zs)+(1.,)*len(zs),
                            control_points_m=tuple(zip(np.linspace(0., length, len(zs)), zs)))

    mirror = PlanarGridlessMirror((("a", Plate(.05, .10, .003, (.03, .09))),), ())
    outer = StripeProfile(edge(.028, .031, .029), edge(.036, .039, .037))
    inner = StripeProfile(edge(.010, .013, .011), edge(.018, .021, .019))
    pair = DualStripeAnalyzer(mirror, .05, .04, outer, inner, .08)
    # Both ends are unchanged. The inner edge now cuts the outer stripe near mid-flight.
    with pytest.raises(ValueError, match="Stripe edges"):
        replace(pair, inner=replace(inner, upper=edge(.018, .045, .019)))
    plain = replace(pair, outer=StripeProfile(edge(.028, .028), edge(.036, .036)),
                    inner=replace(inner, upper=edge(.018, .027)))
    cut = StripeCut(.004, .024, extend_end_m=.02)
    with pytest.raises(ValueError, match="Stripe edges"):
        AnalyzerDesign(plain, cut, cut, None)
    shape = StripeProfile.flat_top(edge(0., .1, length=1.), 1.)
    normalized = NormalizedProfile(shape, .08, .008, base_m=.010)
    optics = replace(pair, inner=normalized, outer=replace(normalized, base_m=.028))
    assert optics.scaled(.5).widths_m(.02) == pytest.approx((.0076, .0076))
    linked = AnalyzerDesign(optics, StripeCut(AffineLength(), .024),
                            StripeCut(AffineLength(), plate_thickness_m=.010), None, .004)
    changed = replace(linked, common_opening_m=.006)
    assert changed.assembly.extract("outer").plate_thickness_m == pytest.approx(.009)
    assert changed.assembly.extract("inner").plate_thickness_m == .010


def test_mirror_slot_follows_end_margins_and_pose_without_moving_the_stack():
    from msdesign.geometry.placement import Placement

    pose = Placement(((1, 0, 0), (0, 0, -1), (0, 1, 0)), translation_m=(.001, 0., 0.))
    plate = Plate(.05, .10, .003, (.01, None), end_margins_m=(.005, .015), pose=pose)
    mirror = PlanarGridlessMirror((("front", plate), ("cover", Plate(.05, .10, .003))), (.12,))
    assert plate.opening() == pytest.approx((.01, .08))
    assert mirror.frames["entrance"].translation_m == pytest.approx((.001, 0., -.005))
    assert mirror.planes[0].normal == pytest.approx((0., -1., 0.))
    assert mirror.frames["front"] == Placement()
    longer = mirror.with_plate("front", length_m=.12)
    assert longer.planes[0].half_widths_m == pytest.approx((.005, .05))
    site = longer.measurement_sites["plate", "front"]
    assert site.frame.translation_m == pytest.approx((.001, -.0015, -.005))
    assert site.aperture.half_widths_m == longer.planes[0].half_widths_m
    assert longer.bodies[1] == mirror.bodies[1]
    assert longer.scaled(.5).planes[0].center_m == pytest.approx((.0005, 0., -.0025))
    with pytest.raises(ValueError, match="margins"):
        replace(plate, slot_m=(.01, .08))
    aligned = mirror.with_plate("front", pose=Placement())
    with pytest.raises(ValueError, match="clearance"):
        aligned.with_plate("cover", pose=Placement(translation_m=(0., 0., -.121)))


def test_flat_stripe_ends_continue_both_parametric_edges_and_leave_free_ends_open():
    from msdesign.adapters.simion.grid import project_grid
    from msdesign.components.stripe_corrector import StripeProfile
    from msdesign.geometry.electrodes import ElectrodeSet

    # y = 10(t + t^2) mm and z = 2t mm. Upper edge uses a different parametrization.
    curve = BSplineCurve(degree=2, knots=(0., 0., 0., 1., 1., 1.),
                         control_points_m=((0., 0.), (.005, .001), (.020, .002)))
    profile = StripeProfile.flat_top(curve, .008)
    extended = profile.extended(before_m=.002, after_m=.003)
    for y in (-.002, -.001, 0., .010, .020, .023):
        assert extended.interval_m(y) == pytest.approx((.001*(math.sqrt(1+400*y)-1), .008), abs=1.e-14)
    for edge in extended.outline().segments[1::2]:
        assert edge.start_m[0] == edge.end_m[0]
    with pytest.raises(ValueError, match="Extension"):
        profile.extended(before_m=.003)
    hump = replace(curve, control_points_m=((0., -.003), (.0005, -.001), (.001, 0.)))
    with pytest.raises(ValueError, match="Stripe edges cross"):
        StripeProfile.flat_top(hump, .0005).extended(after_m=.002)
    for a, b in ((0., 0.), (.001, 0.), (0., .002), (.001, .002)):
        strip = StripeCorrector(profile, .002, .001, a, b, .002, .003)
        assert len(strip.electrodes) == (1 if a or b else 2)
        grid = project_grid(ElectrodeSet.local("s", strip.electrodes), deflection_m=1.e-6)
        xyz = np.array([(0., y, .004) for y in (-.002, -.0015, 0., .020, .022, .023)])
        nodes = np.rint((xyz-grid.origin_m)/grid.pitch_m).astype(int)
        assert list(grid.nodes[tuple(nodes.T)] != 0) == [bool(a)]*2 + [False]*2 + [bool(b)]*2


def test_prism_bias_agrees_with_two_physical_steps_and_both_charge_signs():
    from msdesign.adapters.simion.grid import project_grid
    from msdesign.geometry.electrodes import ElectrodeSet

    prism = RightAnglePrism(.01, .002, .003)
    for face in prism.planes:
        frame = prism.frames[face.name]
        assert frame.translation_m == pytest.approx(face.center_m)
        assert frame.rotation[:, 2] == pytest.approx(face.normal)
        assert frame.rotation[:, 0] == pytest.approx(face.width_axis)
    a, b = np.radians([4., 1.8])
    energy = 4000.
    barrier = required_barrier_v(energy, a, b)
    assert -154 < barrier < -152
    assert exit_angle_rad(energy, a, barrier) == pytest.approx(b)
    for charge in (-1, 1):
        qm = ion(100., charge).charge_to_mass_c_kg
        incoming = np.sqrt(2*abs(qm)*energy)*np.array([0., np.sin(a), np.cos(a)])
        inside = potential_step(incoming, (0., -1., 1.), qm, charge*barrier)
        result = potential_step(inside, (0., 1., 1.), qm, -charge*barrier)
        assert np.linalg.norm(result) == pytest.approx(np.linalg.norm(incoming))
        assert np.arctan2(result[1], result[2]) == pytest.approx(b)
        pair = RightAnglePrism(.025, .004, .010)
        start = np.array([0., -.0125, -.03])
        ray = pair.transit(start, incoming, species=ion(100., charge), bias_v=barrier*charge)
        np.testing.assert_allclose(ray.velocity_m_s, result)
        np.testing.assert_allclose(start+incoming*ray.approach_s, ray.entry_m)
        np.testing.assert_allclose(ray.entry_m+inside*ray.transit_s, ray.exit_m)
        with pytest.raises(ValueError, match="open prism"):
            pair.transit([.002, -.0125, -.03], incoming, species=ion(100., charge), bias_v=0.)
    with pytest.raises(ValueError, match="transmitted"):
        exit_angle_rad(energy, a, -energy)
    prism = RightAnglePrism(.025, .004, .010)
    left, right = prism.planes
    assert np.dot(left.normal, right.normal) == pytest.approx(0.)
    assert left.in_aperture((0., -.0125, -.0125)) and not left.in_aperture((.003, -.0125, -.0125))
    assert prism.electrodes[0].body.bounds_m[0] == pytest.approx((-.012, -.025, -.025))
    assert set(prism.wiring("p1").inputs).isdisjoint(prism.wiring("p2").inputs)
    assert prism.wiring("p1").inputs == {("p1", "bias")}
    ground = prism.wiring("p1").rows["p1", "grounded_shield"]
    assert not ground.gains and ground.offset_v == 0.
    taller = replace(prism, frame_z_width_m=.005)
    delta = np.subtract(taller.electrodes[2].body.bounds_m[1], prism.electrodes[2].body.bounds_m[1])
    assert delta == pytest.approx((0., 0., .003))
    assert taller.planes == prism.planes
    # Probe the two lands, then the sloping clearance and its adjacent frame.
    probes = np.array([[0., -28., 0.], [0., 3., 0.], [3., -12.5, 13.5], [3., -12.5, 14.5]])*.001
    for low, high in ((0., 0.), (.001, 0.), (0., .002), (.001, .002)):
        pair = replace(prism, start_bridge_m=low, end_bridge_m=high)
        plates = pair.electrodes
        assert len(plates) == (3 if low or high else 4)
        lo, hi = plates[2].body.bounds_m
        assert (lo[0], lo[1]+hi[1], lo[2]+hi[2]) == pytest.approx((-.005, -.025, 0.))
        grid = project_grid(ElectrodeSet.local("p1", plates), deflection_m=1e-6)
        indices = np.rint((probes-grid.origin_m)/grid.pitch_m).astype(int)
        metal = grid.groups["p1", "grounded_shield"]
        assert list(grid.nodes[tuple(indices.T)]) == [metal if low else 0, metal if high else 0, 0, metal]
    for invalid in (dict(start_bridge_m=.0025), dict(end_bridge_m=.0021), dict(end_bridge_m=-.001)):
        with pytest.raises(ValueError, match="bridge"):
            replace(prism, **invalid)


def test_single_tilt_and_two_parallel_bands_match_locally_but_not_across_energy():
    # The same bare period and common reference are used on both sides.
    design = 4000.
    voltages = (800., 400.)
    length = .34

    def shortening(y):
        return 25e-6 * (1 + y/length)

    def target(e, y):
        return drift.axial_changes(e, widths_m=(.05,), biases_v=(800.,), shortening_m=shortening(y))

    def widths(y):
        a, b = target(design, y)
        match = drift.match_two_bands(design, biases_v=voltages, action_change=a, period_change=b)
        assert 103 < match.condition < 104
        return match.changes_m

    def parallel(e, y):
        return drift.axial_changes(e, widths_m=widths(y), biases_v=voltages)

    for y in (0., .17, .34):
        assert min(widths(y)) > 0
        assert parallel(design, y) == pytest.approx(target(design, y), abs=1e-15)
    assert widths(length) == pytest.approx((.03478557462764, .03227467005795))
    options = dict(axial_energy_v=design, mirror_reduced_period_m_v=.0087,
                   entry_m=0., turn_m=length, quadrature_order=32)
    single = drift.stripe_drift(**options, widths_m=lambda y: (.05,), biases_v=(800.,), shortening_m=shortening)
    pair = drift.stripe_drift(**options, widths_m=widths, biases_v=voltages)
    assert pair.period_ratio == pytest.approx(single.period_ratio, rel=1e-8)
    assert pair.slow_energy_per_charge_v == pytest.approx(single.slow_energy_per_charge_v, rel=1e-12)

    # Independent check from the sum of transit times in the physical intervals.
    w1, w2 = widths(length)
    for e, expected_ns in [(3900., -.14334025), (4100., .12636094)]:
        delta = parallel(e, length)[1] - target(e, length)[1]
        direct = ((w1-.05)/math.sqrt(e-800) + w2/math.sqrt(e-400)
                  + (.05+shortening(length)-w1-w2)/math.sqrt(e))
        assert delta == pytest.approx(direct, abs=1e-18)
        assert delta * math.sqrt(2/ion(100., 1).charge_to_mass_c_kg)*1e9 == pytest.approx(expected_ns)
        for response in (parallel, target):
            derivative = (response(e+.01, length)[0] - response(e-.01, length)[0])/.02
            assert derivative == pytest.approx(response(e, length)[1], rel=1e-9)
    for biases in [(0., 400.), (800., 800.), (4000., -400.)]:
        with pytest.raises(ValueError):
            drift.match_two_bands(design, biases_v=biases, action_change=1., period_change=0.)


def test_prism_preserves_spent_count_separately_from_field_fit():
    target = proposals.PrismTarget(0, 0, .0001, .01)
    seed, limits = [2, -2], [[1, 3], [-3, -1]]
    policy = proposals.PrismPolicy(seed, limits, max_flights=3)
    seed[0] = limits[0][1] = 4
    assert policy.seed_v == (2., -2.) and policy.bounds_v[0] == (1., 3.)
    with pytest.raises(ValueError):
        replace(policy, active_axes=[False, 1])
    old = proposals.PrismTrial((1., -1.), "previous", "valid", .1, .1)
    failure = proposals.PrismTrial((2., -2.), "current", "not_started")
    capped = replace(failure, status="truncated")
    next_ = proposals.choose_prism_trial(target, policy, [old, failure], field_id="current")
    assert (next_.action, next_.flights, next_.fit_points, next_.voltages_v) == (
        "fly", 1, 0, (2., -2.))
    next_ = proposals.choose_prism_trial(target, policy, [old, failure, capped], field_id="current")
    assert (next_.action, next_.flights, next_.fit_points, next_.voltages_v) == (
        "fly", 2, 0, (1.5, -1.5))
    unknown = replace(capped, status="unknown")
    assert proposals.choose_prism_trial(target, policy, [old, capped, unknown],
                                    field_id="current").reason == "execution_unknown"
    flown = proposals.PrismTrial(next_.voltages_v, "current", "flown")
    recovery = proposals.choose_prism_trial(target, policy, [old, capped, flown], field_id="current")
    assert (recovery.action, recovery.flights) == ("analyze", 3)
    analyzed = replace(flown, status="valid", position_m=.002, angle_rad=.03)
    final = proposals.choose_prism_trial(target, policy, [old, capped, analyzed], field_id="current")
    assert (final.reason, final.flights, final.fit_points) == ("budget_exhausted", 3, 1)


def test_drift_reports_multiple_no_and_incompatible_roots():
    nodes = (.5, 1.5, 2.5, 3.5)
    options = dict(target_k=2., energy_tolerance_v=1e-10, ratio_tolerance=1e-8)
    multiple = drift.solve_slow_energy(lambda e: 2 + (e - 1) * (e - 3), nodes, **options)
    assert multiple.status == "selection_required"
    assert multiple.slow_energies_per_charge_v == pytest.approx((1., 3.))
    assert drift.solve_slow_energy(lambda e: 2 + e, nodes, **options).status == "not_found"
    assert drift.solve_slow_energy(lambda e: 2 + e, nodes, branch_directions=(1, 1, 1),
                                   **options).status == "no_root"
    assert drift.solve_slow_energy(lambda e: 1 if e < 2 else 3, nodes, **options).status == "numerical_failure"
    partial = drift.solve_slow_energy(lambda e: 1 if e < 2 else 5-e, nodes, **options)
    assert partial.status == "partial" and partial.slow_energies_per_charge_v == pytest.approx((3.,))
    assert partial.rejected == ((1.5, 2.5, "unresolved_root"),)
    with pytest.raises(ValueError, match="bad data"):
        drift.solve_slow_energy(lambda e: float("bad data"), nodes, **options)


def test_tangent_branch_exclusions_and_implicit_sensitivity():
    from msdesign.analysis.sensitivity import implicit_slope

    def tangent(e):
        return 2 + (e-2)**2

    options = dict(target_k=2., energy_tolerance_v=1e-12, ratio_tolerance=1e-10)
    missed = drift.solve_slow_energy(tangent, [1, 3], **options)
    assert missed.status == "not_found" and missed.unresolved_v == ((1., 3.),)
    nodes = (1, 2, 3)
    assert drift.solve_slow_energy(tangent, nodes, **options).status == "candidate"
    found = drift.solve_slow_energy(tangent, nodes, branch_directions=(-1, 1), **options)
    assert found.status == "unique" and found.slow_energies_per_charge_v == (2.,)
    assert found.ratio_residuals == (0.,) and not found.unresolved_v
    with pytest.raises(ValueError, match="contradict"):
        drift.solve_slow_energy(tangent, nodes, branch_directions=(1, 1), **options)
    with pytest.raises(ArithmeticError, match="simple root"):
        implicit_slope(derivative_x=1e-11, derivative_p=1., derivative_x_error=1e-10)

    def limited(energy):
        if energy >= 3:
            raise drift.OutsideBranch("non-transmitting")
        return energy

    partial = drift.solve_slow_energy(limited, nodes, branch_directions=(1, 0), **options)
    assert partial.status == "partial" and partial.unresolved_v == ((2., 3.),)
    assert partial.rejected == ((3., 3., "non-transmitting"),)
    shape = dict(width_m=.04, drift_length_m=.08, kappa=.5)
    slow = drift.ideal_slow_energy_v(100., **shape, target_k=2.)
    assert slow == 25. and drift.period_ratio(100., slow, **shape) == 2.
    # K proportional to E^(-1/2), so dE/dK = -2E/K.
    assert implicit_slope(derivative_x=-1/25, derivative_p=-1.) == -25.
    with pytest.raises(ValueError):
        drift.period_ratio(100., -1., **shape)


def test_stripe_reconstruction_retains_the_basis_for_an_archived_match():
    # sqrt(100-(-21))-sqrt(100) = 1. The endpoint width difference is 1.
    inputs = dict(axial_energy_v=100., mirror_reduced_period_m_v=2., entry_m=0.,
                  turn_m=1., widths_m=lambda y: (2-y,), quadrature_order=32)
    seed = drift.stripe_drift(**inputs, biases_v=(-21.,))
    assert seed.slow_energy_per_charge_v == pytest.approx(1.)
    result = drift.select_stripe_drift(**inputs, bias_seed_v=(-21.,), slow_search_v=(.25, 2.),
                                       target_k=seed.period_ratio, energy_tolerance_v=1e-10,
                                       ratio_tolerance=1e-9)
    assert result.search.status == "candidate"
    assert result.search.unresolved_v == ((.25, 2.),)
    candidate, = result.candidates
    assert candidate.biases_v == pytest.approx((-21.,), abs=1e-8)


def test_stripe_phase_reconstructs_signed_half_cycle_from_track():
    t = np.linspace(-.11, 3.19, 331)
    z = np.cos(math.pi * t)
    vz = -math.pi * np.sin(math.pi * t)
    y = 4 - (t - 1.7) ** 2
    vy = 2 * (1.7 - t)
    pos = np.column_stack((.1*t, y, z))
    v = np.column_stack((np.full_like(t, .1), vy, vz))
    gate = dict(target_k=1.5, after_time_s=t[0], mirror_regions_m=((-1.1, -.9), (.9, 1.1)))
    original = SampledTrack(t, pos, v, TrackEnd(1, StopReason.DURATION, complete=True))
    path = return_phase.fast_pass(original, **gate, first_side=1)
    result = path.stripe_phase()
    assert result.fast_turn_numbers == (1, 2)
    assert result.central_direction_z == 1
    assert result.adjacent_slow_velocity_signs == (1, -1)
    assert path.branch == (1, 3, ((2, -1),)) and len(path.centers) == 3
    # The ray clears the slot going into the negative mirror and enters metal coming out.
    from msdesign.geometry.electrodes import Body, Electrode, ElectrodeSet
    from msdesign.geometry.placement import Placement

    plate = Plate(1., 6., .05, (.2, 5.)).solid()
    body = Body("front", plate, Placement(translation_m=(0., 2., -.95)))
    mirrors = ElectrodeSet.local("negative", [Electrode(body, "ground")])
    early = return_phase.fast_pass(original, **dict(gate, target_k=.5), first_side=1, geometry=mirrors)
    assert early.turns == path.turns[:2]
    with pytest.raises(ValueError, match="recorded inside.*negative.*front"):
        return_phase.fast_pass(original, **gate, first_side=1, geometry=mirrors)
    with pytest.raises(ValueError, match="outside"):
        return_phase.fast_pass(original, **gate, first_side=-1)
    outside = dict(gate, mirror_regions_m=((-1.1, -.9), (.1, .2)))
    with pytest.raises(ValueError, match="outside"):
        return_phase.fast_pass(original, first_side=1, **outside)
    assert result.slow_turn_time_s == pytest.approx(1.7)
    residual = result.residual_m(turn_y_m=4.01, phase_y_m=4-1.3**2-.02)
    from msdesign.analysis.sensitivity import Slopes
    options = dict(point=dict(s1=1., s2=2.), bounds=dict(s1=(0., 1.005), s2=(1., 3.)),
                   scales=dict(s1=.01, s2=.01), residuals=dict(turn=residual[0], phase=residual[1]),
                   tolerances=dict(turn=1e-4, phase=1e-4), rank_tolerance=1e-9)
    step = proposals.coupled_step(response=Slopes(np.eye(2), np.eye(2)), **options)
    assert step.proposal == pytest.approx((1.005, 1.98), abs=3e-5)
    assert step.active_bounds == ("s1",) and step.status == "proposal"
    singular = Slopes(np.ones((2, 2)), np.ones((2, 2)))
    assert proposals.coupled_step(response=singular, **options).status == "rank_deficient"
    unstable = Slopes(-np.eye(2), np.eye(2))
    assert proposals.coupled_step(response=unstable, **options).status == "check_response"
    trade = np.array([[1.], [1.], [-.25]])
    conflict = proposals.coupled_step(point={"s1": 0.}, bounds={"s1": (-2., 2.)}, scales={"s1": 1.},
                                     residuals=dict(a=1., b=1., c=1.), tolerances=dict(a=.1, b=.1, c=.1),
                                     response=Slopes(trade, trade), rank_tolerance=1e-8)
    assert conflict.status == "tradeoff" and conflict.proposal is None
    assert conflict.fit.bounded_norm < conflict.fit.initial_norm and conflict.fine_residual[-1] > 1.
    assert result.slow_turn_y_m == pytest.approx(4., abs=3e-5)
    assert result.phase_y_m == pytest.approx(4 - 1.3 ** 2, abs=3e-5)
    # A later reversal cannot disappear behind the first accepted event.
    rebound = v.copy()
    rebound[t > 2.45, 1] *= -1
    extra = SampledTrack(t, pos, rebound, TrackEnd(1, StopReason.DURATION, complete=True))
    with pytest.raises(ValueError, match="reverse drift"):
        return_phase.fast_pass(extra, first_side=1, **gate).stripe_phase()
    with pytest.raises(ValueError, match="complete Stripe fast phase"):
        short = SampledTrack(t[:-50], pos[:-50], v[:-50], TrackEnd(1, StopReason.DURATION, complete=True))
        return_phase.fast_pass(short, first_side=1, **gate)


def test_sampled_axial_period_matches_constant_field_mirrors():
    z = np.array([-.3, -.2, -.1, 0, .1, .2, .3])
    electric = np.array([1000., 1000., 1000., 0, -1000., -1000., -1000.])
    # Linear E on the central 0.1 m gives opposing V=5000*z**2.
    # Beyond that point, V rises from 50 V at 1000 V/m.
    energy = 200.
    exact_each = math.asin(.1 * math.sqrt(5000 / energy)) / math.sqrt(5000)
    exact_each += 2 * math.sqrt(energy - 50) / 1000
    measured = mirror_period.sampled_period(z, electric, energy)
    assert measured.turns_m == pytest.approx((-.25, .25))
    assert measured.reduced_period_m_v == pytest.approx(2 * exact_each, abs=1e-14)

def test_prism_handoff_uses_outward_aperture_after_negative_mirror(tmp_path, monkeypatch):
    t = np.arange(10., dtype=float) * 1e-6
    pos = np.column_stack((np.zeros(10), np.linspace(-.051, -.006, 10),
                           np.array([3, -30, -101, -110, -250, -90, -20, 40, 250, 210]) * .001))
    vel = np.column_stack((np.zeros(10), np.full(10, 1000.),
                           np.array([-40, -40, -40, -40, -1, 40, 40, 40, 5, -40]) * 1000.))
    options = dict(first_prism_exit=ObservationPlane.axial("p1", -.100),
                   negative_mirror_bounds_z_m=(-.32, -.102),
                   negative_mirror_entrance=ObservationPlane.axial("mirror", -.102),
                   second_prism_entry=ObservationPlane.axial("p2", -.026), second_entry_y_m=(-.026, 0.))
    track = SampledTrack(t, pos, vel, TrackEnd(1, StopReason.DURATION, complete=True))
    first = measure_prism_handoff(track, **options)
    assert first.position_m[2] == pytest.approx(-.026)
    assert first.velocity_m_s[2] == 40000.
    handoff = dict(options, p2_reference=ObservationPlane.axial("reference", .033),
                   p2_aperture_xy_m=((-0.002, 0.002), (-.032, .003)), positive_mirror_bounds_z_m=(.102, .320))
    second = measure_prism_handoff(track, **handoff, stage="second_prism")
    assert second.time_s > first.time_s
    assert second.angle_rad == pytest.approx(math.atan(1 / 40))
    assert second.turn_time_s > second.time_s

    from msdesign.adapters.simion import trajectories
    from msdesign.compute.dual_stripe_mr_tof.operating import evaluate_prism
    from msdesign.particles import ParticleRelease
    from msdesign.tracing.motion import MotionOrigin

    with pytest.raises(ValueError, match="bracket"):
        return_phase.stripe_passage(track, target_k=1.5, handoff=handoff, max_bracket_s=1e-8)
    source = ParticleRelease(ion(524, 1), [1], [1.], [0.], pos[:1], vel[:1], role="reference")
    work = tmp_path/"p2"
    work.mkdir()
    motion = trajectories.FlightTracks(work, source, (replace(track, origin=MotionOrigin(source, work.name)),))
    monkeypatch.setattr(trajectories, "read_trajectories", lambda *args, **kw: motion)
    params = dict(reader=trajectories, planes=(handoff["p2_reference"],), reference_id=1,
                  voltages_v=(1., 2.), field_id="field")
    trial, observation, details = evaluate_prism(work, source, handoff=handoff, **params)
    assert trial.angle_rad == second.angle_rad and details["time_s"] == second.time_s
    assert observation.origin.trial == work.name
    missed = dict(handoff, second_entry_y_m=(-.004, 0.))
    trial, _, details = evaluate_prism(work, source, handoff=missed, **params)
    assert trial.status == "invalid" and "required signed" in details["reason"]
    with pytest.raises(ValueError, match="positive mirror"):
        evaluate_prism(work, source, handoff=dict(missed, p2_reference=None), **params)


def test_detector_incident_crossing_requires_finite_aperture_and_inward_velocity():
    from msdesign.analysis.detection.incidents import Incidents
    from msdesign.particles.release import ParticleRelease
    from msdesign.tracing.crossings import observe_tracks
    from msdesign.tracing.motion import MotionOrigin

    time = np.arange(6.)
    pos = np.column_stack((np.zeros(6), [7, 7, 7, 0, 0, 0], [1, -1, 0, 1, -1, -2]))
    velocity = np.column_stack((np.zeros(6), np.zeros(6), [-1, -1, 1, -1, -1, -1]))
    detector = PlanarCollector(Box(2., 2., .01))
    plane, = detector.planes
    assert replace(detector, offset_m=.001).planes[0].center_m == (0., 0., .001)
    assert detector.electrodes[0].body.bounds_m[1][2] == 0.
    source = ParticleRelease(ion(100, 1), [1], [1.], [0.], pos[:1], velocity[:1])
    track = SampledTrack(time, pos, velocity, TrackEnd(1, StopReason.DURATION, complete=True),
                         origin=MotionOrigin(source, "return"))
    obs = observe_tracks(source, (track,), (plane,), method="linear")
    hit = Incidents(observation=obs, plane=plane, crossing=1).entrance(0)
    assert hit.time_s == pytest.approx(3.5)
    assert hit.velocity_m_s[2] < 0


def test_archived_frame_and_signed_focus_after_oa_rotation():
    from research.compact_mr.geometry import (
        detector_geometry, oa_placement, observation_planes, prism_geometry,
    )
    from msdesign.assemblies.models.return_detection import detector_focus
    from msdesign.particles import ParticleRelease
    from msdesign.tracing.observations import Observation

    frame = "astral.xyz.reflection_z.drift_y.transverse_x.v2"
    pose = dict(from_frame_id="orthogonal_accelerator_exit_origin_v1", to_frame_id=frame,
                translation_mm=[0., -57., 0.], rotation=[[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    placement = oa_placement({"oa_pose": pose})
    birth_axis = placement.vector([0, 0, 1])
    face = dict(frame_id=frame, instance_id="mr_entry", surface_id="detector", offset_mm=.5,
                normal=[0, 0, 1], center_mm=[0, -62., 97.5],
                rectangle=dict(axes=[[1, 0, 0], [0, 1, 0]], half_widths_mm=[25, 25]))
    plane, offset = detector_geometry({"incident_plane": face})
    assert offset == pytest.approx(.0005)
    row = dict(frame_id=frame, normal=[-1, 0, 0], center_mm=[1, 2, 3], radius_mm=5.)
    protocol = dict(plane_observation_authority={"monitor": row})
    monitor = observation_planes(protocol, .6)["monitor"]
    assert monitor.center_m == pytest.approx([.0006, .0012, .0018])
    assert monitor.normal == (-1., 0., 0.) and monitor.radius_m == pytest.approx(.003)
    names = ("first_prism_exit", "negative_mirror_entrance", "negative_mirror_entrance", "second_prism_entry")
    entry = [dict(observation_id=k, direction="inward" if i < 2 else "outward") for i, k in enumerate(names)]
    entry[-1]["y_bounds_mm"] = [-26., 0.]
    arm = dict(frame_id=frame, particle_id=17, entry_path=entry, arm_observation_id="p2_low_field_reference",
               arm_aperture_mm=dict(x_mm=[-2., 2.], y_mm=[-32., 3.]),
               mirror_regions=dict(positive=dict(z_min_mm=102., z_max_mm=320.),
                                   negative=dict(z_min_mm=-320., z_max_mm=-102.)))
    record = dict(plane_observation_authority=dict.fromkeys((*names, "p2_low_field_reference"), row),
                  mirror_turn=arm)
    _, windows = prism_geometry(record, .6, reference_id=17)
    assert windows["second_entry_y_m"] == pytest.approx((-.0156, 0.))
    with pytest.raises(ValueError, match="(?i)reference particle"):
        prism_geometry(record, .6, reference_id=23)
    entry.reverse()
    with pytest.raises(ValueError, match="(?i)path"):
        prism_geometry(record, .6, reference_id=17)
    row["frame_id"] = "other"
    with pytest.raises(ValueError, match="(?i)frame"):
        observation_planes(protocol, .6)
    face["rectangle"]["axes"][1] = [1, 0, 0]
    with pytest.raises(ValueError, match="(?i)second axis"):
        detector_geometry({"incident_plane": face})

    source = ParticleRelease(ion(524, 1), [1, 2, 3], [1]*3, [0]*3,
                             placement.position([[0, 0, z] for z in (-.001, 0, .001)]), np.zeros((3, 3)))
    contact = np.array(plane.center_m) - offset*np.asarray(plane.normal)
    arrivals = Observation((plane,), (-1,), [3, 1, 2], [3e-6, 1e-6, 2e-6],
                           [plane.center_m]*3, [[0, 0, -1]]*3, [0]*3, [-1]*3, [1]*3,
                           [TrackEnd.at_state(pid, StopReason.CONTACT, 4e-6, contact, (0,0,-1))
                            for pid in source.particle_id], method="fixture", source=source)
    def slope(axis):
        return detector_focus(arrivals, reference_ids=[2, 3, 1], offset_m=offset,
                              birth_axis=axis).slope_s_m
    assert slope(birth_axis) == pytest.approx(.001)
    assert slope(-birth_axis) == pytest.approx(-.001)
    with pytest.raises(ValueError, match="(?i)birth axis"):
        slope([0, 0, 1])


def test_detector_requires_body_last_inward_branch_depth_and_active_gate():
    from msdesign.analysis.beam.passage import contact_outcomes
    from msdesign.physics.quantities import Axis
    from msdesign.analysis.detection.incidents import Incidents
    from msdesign.particles.release import ParticleRelease
    from msdesign.tracing.motion import MotionOrigin
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.terminal import BoundaryEvent

    source = ParticleRelease(ion(100, 1), [1, 2, 3, 4], [1]*4, [0]*4, np.zeros((4, 3)), np.zeros((4, 3)),
                             weight_kind="count", weight_basis="one ion per row")
    plane = ObservationPlane.axial("entrance", 0., "mr", radius_m=.002)
    target = ("mr", "sensor")

    def contact(pid, body):
        hit = None if body is None else BoundaryEvent(4., "electrode", "selection", body)
        return TrackEnd.at_state(pid, StopReason.CONTACT, 4., [0, 0, -.001], [0, 0, -1], boundary=hit)

    ends = [contact(1, target), contact(2, ("other", "sensor")), contact(3, None), contact(4, target)]
    rows = [(pid, 1., plane.center_m, [0, 0, -1], 0, -1, 1) for pid in source.particle_id]
    rows.extend([(4, 2., plane.center_m, [0, 0, 1], 0, 1, 1), (4, 3., plane.center_m, [0, 0, -1], 0, -1, 2)])
    obs = Observation.from_crossings(source, (plane,), rows, ends, method="test",
                                     origin=MotionOrigin(source, "return"))
    assert contact_outcomes(obs, target=target).passed_ids.tolist() == [1, 4]
    opts = dict(plane=plane, target=target, offset_m=.001, depth_atol_m=1e-8, gate_s=(3., 4.))
    events = Incidents(observation=obs, crossing=1, **opts)
    detected = events.outcomes
    from msdesign.assemblies.models.return_detection import return_beam
    from msdesign.analysis.beam.passage import dynamic_aperture
    report = return_beam(Incidents(observation=obs, crossing=2, **opts), origin_s=.5)
    assert report.particle_ids.tolist() == [4]
    assert report.outcomes.totals().population.count == 4
    np.testing.assert_allclose(report.timing.mean, [2.5, 3.5])
    outcomes, cell = dynamic_aperture(obs, path=[(plane.key, d) for d in (-1, 1, -1)],
                                      coordinates=[.1, .2, 1.1, 1.2], edges=[[0., 1., 2.]],
                                      particle_ids=[1, 2, 3, 4], sample_weights=[1, 2, 1, 3],
                                      axes=[Axis("amplitude", "m")], end_on=("contact",))
    assert cell.axes[0].quantity == "amplitude"
    assert outcomes.combine(detected, require="all").failed_ids.tolist() == [1, 2, 3, 4]
    assert outcomes.passed_ids.tolist() == [4]
    np.testing.assert_allclose(cell.lower, [0., .75])
    assert detected.passed_ids.tolist() == [1] and detected.missing_ids.tolist() == [3]
    assert set(detected.failed_ids) == {2, 4}
    assert report.outcomes.passed_ids.tolist() == [4]
    assert not Incidents(observation=obs, crossing=1, **dict(opts, gate_s=(0., 3.))).outcomes.passed_ids.size
    # The return gate uses physical contact time. Electronics use delayed timestamps.
    from msdesign.analysis.detection.response import linear_response
    from msdesign.measurement.response import ResponseScope
    from msdesign.measurement.electronics import pulses
    from msdesign.measurement.signals import Impulse

    response = ResponseScope("impact", "charge", (("mr", "conversion"),), "fixed", "synthetic")
    settings = dict(response=response, efficiency={1: .6}, delay_s=1., jitter_s={1: -.25},
                    window_s=(4., 7.), gates_s=[(4.75, 5.), (5.5, 6.)])
    result = linear_response(events, **settings)
    assert result.events.outcomes.missing_ids.tolist() == [3]
    assert result.hit_s.tolist() == [4.] and result.candidate_s.tolist() == [4.75]
    assert result.expected_weight.tolist() == [.6] and result.live_fraction == .25
    closed = linear_response(events, **dict(settings, gates_s=[(4., 4.75)]))
    assert closed.expected_weight.tolist() == [0.] and not closed.in_gate[0]
    assert closed.ungated_weight.tolist() == [.6]
    shape = Impulse([0., .25, .5], [0., 2., 0.], "V/C",
                    ResponseScope("charge", "volts", (("amp", "gain"),), "fixed", "synthetic"))
    for mean in (result, closed):
        inputs = mean.expected_charge(("mr", "anode"), charge_c=1.)
        signal = pulses(inputs, shape, [4.75, 5., 5.25])
        assert signal.values.tolist() == [0., 1.2, 0.] and signal.scope == "expectation"
    with pytest.raises(ValueError):
        result.expected_charge(("other", "anode"), charge_c=1.)
    for changes in (dict(efficiency=1.1), dict(jitter_s={4: 0.}), dict(delay_s=.1),
                    dict(gates_s=[(4., 5.), (4.5, 6.)])):
        with pytest.raises(ValueError):
            linear_response(events, **dict(settings, **changes))
