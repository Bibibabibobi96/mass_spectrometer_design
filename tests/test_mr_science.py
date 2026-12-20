import math
from dataclasses import replace

import numpy as np
import pytest

from msdesign.tracing.motion import SampledTrack
from msdesign.tracing.terminal import StopReason, TrackEnd

from msdesign.geometry.curves import BSplineCurve, Polynomial
from msdesign.geometry.placement import scale_points
from msdesign.geometry.shapes import ObservationPlane
from msdesign.physics import ion
from msdesign.components.multi_reflection_tof import drift, geometry, mirror, prism, stripe


def test_similarity_scales_the_mirror_turn_clock_and_stripe_shape():
    species = ion(mass_u=100, charge_state=1)
    speed = 18000.
    initial = mirror.reflect(species, speed, [0, .1, .2], [0, -30, 600])
    compact = mirror.reflect(species, speed, [0, .06, .12], [0, -30, 600])
    assert compact.turn_m == pytest.approx(.6 * initial.turn_m)
    assert compact.round_trip_s == pytest.approx(.6 * initial.round_trip_s)
    assert compact.return_velocity_m_s == initial.return_velocity_m_s == -speed
    assert compact.entrance_axial_energy_j == initial.entrance_axial_energy_j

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


def test_stripe_uses_named_edges_and_changes_only_the_requested_branch():
    def curve(height):
        return dict(basis="cubic_bspline", order=4, knots=[2]*4 + [5]*4,
                    control_points_yz_mm=[(y, height) for y in (0, 10, 20, 30)])

    first = dict(lower_edge=curve(10), upper_edge=dict(basis="constant_z", z_mm=22))
    second = dict(lower_edge=curve(3), upper_edge=curve(12))
    record = dict(coordinate_system=dict(frame_id="test"),
                  mirror=dict(length_y_mm=40, half_separation_mm=30, outer_width_x_mm=10,
                              beam_slot=dict(length_y_mm=20), beam_slot_width_mm=2,
                              electrode_thicknesses_mm=[1, 1], inter_electrode_gaps_mm=[2]),
                  dual_stripe_l0=dict(manufactured_design_abs_drift_length_L_mm=30),
                  dual_stripe=dict(theory_profile=dict(set_1=first, set_2=second)))
    mr = geometry.from_physical_model(record)
    assert mr.set_1_lower.parameter_range == (2., 5.)
    assert mr.stripe_1_path_m(.015) == pytest.approx(.024)
    controls = list(mr.set_1_lower.control_points_m)
    controls[1] = (.01, .014)
    variant = replace(mr, set_1_lower=replace(mr.set_1_lower, control_points_m=controls))
    assert variant.stripe_1_path_m(.015) == pytest.approx(.021)
    assert variant.scaled(.6).stripe_1_path_m(.009) == pytest.approx(.0126)
    assert mr.stripe_1_path_m(.015) == pytest.approx(.024)
    assert variant.stripe_2_path_m(.015) == mr.stripe_2_path_m(.015) == pytest.approx(.018)
    reversed_edge = replace(mr.set_1_lower, control_points_m=controls[::-1])
    assert replace(mr, set_1_lower=reversed_edge).stripe_1_path_m(.01) == pytest.approx(variant.stripe_1_path_m(.01))
    controls[1] = (.025, .014)
    with pytest.raises(ValueError, match="(?i)monotonic"):
        replace(mr, set_1_lower=replace(mr.set_1_lower, control_points_m=controls))
    first["lower_edge"] = dict(basis="polyline", samples=[(0, 10), (30, 10)])
    with pytest.raises(ValueError, match="(?i)cubic"):
        geometry.from_physical_model(record)


def test_prism_preserves_spent_count_separately_from_field_fit():
    target = prism.PrismTarget(0, 0, .0001, .01)
    seed, limits = [2, -2], [[1, 3], [-3, -1]]
    policy = prism.PrismPolicy(seed, limits, max_flights=3)
    seed[0] = limits[0][1] = 4
    assert policy.seed_v == (2., -2.) and policy.bounds_v[0] == (1., 3.)
    with pytest.raises(ValueError):
        replace(policy, active_axes=[False, 1])
    old = prism.PrismTrial((1., -1.), "previous", "valid", .1, .1)
    failure = prism.PrismTrial((2., -2.), "current", "not_started")
    capped = replace(failure, status="truncated")
    next_ = prism.choose_prism_trial(target, policy, [old, failure], field_id="current")
    assert (next_.action, next_.flights, next_.fit_points, next_.voltages_v) == (
        "fly", 1, 0, (2., -2.))
    next_ = prism.choose_prism_trial(target, policy, [old, failure, capped], field_id="current")
    assert (next_.action, next_.flights, next_.fit_points, next_.voltages_v) == (
        "fly", 2, 0, (1.5, -1.5))
    unknown = replace(capped, status="unknown")
    assert prism.choose_prism_trial(target, policy, [old, capped, unknown],
                                    field_id="current").reason == "execution_unknown"
    flown = prism.PrismTrial(next_.voltages_v, "current", "flown")
    recovery = prism.choose_prism_trial(target, policy, [old, capped, flown], field_id="current")
    assert (recovery.action, recovery.flights) == ("analyze", 3)
    analyzed = replace(flown, status="valid", position_m=.002, angle_rad=.03)
    final = prism.choose_prism_trial(target, policy, [old, capped, analyzed], field_id="current")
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
                  turn_m=1., widths_m=(lambda y: 2-y,), quadrature_order=32)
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
    pos = np.column_stack((np.zeros_like(t), y, z))
    v = np.column_stack((np.zeros_like(t), vy, vz))
    result = stripe.phase_from_track(SampledTrack(t, pos, v, TrackEnd(1, StopReason.DURATION, complete=True)), target_k=1.5)
    assert result.fast_turn_numbers == (1, 2)
    assert result.central_direction_z == 1
    assert result.adjacent_slow_velocity_signs == (1, -1)
    assert result.slow_turn_time_s == pytest.approx(1.7)
    assert result.slow_turn_y_m == pytest.approx(4., abs=3e-5)
    assert result.phase_y_m == pytest.approx(4 - 1.3 ** 2, abs=3e-5)
    with pytest.raises(ValueError, match="complete Stripe fast phase"):
        short = SampledTrack(t[:-50], pos[:-50], v[:-50], TrackEnd(1, StopReason.DURATION, complete=True))
        stripe.phase_from_track(short, target_k=1.5)


def test_sampled_axial_period_matches_constant_field_mirrors():
    z = np.array([-.3, -.2, -.1, 0, .1, .2, .3])
    electric = np.array([1000., 1000., 1000., 0, -1000., -1000., -1000.])
    # Linear E on the central 0.1 m gives opposing V=5000*z**2.
    # Beyond that point, V rises from 50 V at 1000 V/m.
    energy = 200.
    exact_each = math.asin(.1 * math.sqrt(5000 / energy)) / math.sqrt(5000)
    exact_each += 2 * math.sqrt(energy - 50) / 1000
    measured = mirror.sampled_period(z, electric, energy)
    assert measured.turns_m == pytest.approx((-.25, .25))
    assert measured.reduced_period_m_v == pytest.approx(2 * exact_each, abs=1e-14)

def test_prism_handoff_uses_outward_aperture_after_negative_mirror():
    t = np.arange(10., dtype=float) * 1e-6
    pos = np.column_stack((np.zeros(10), np.linspace(-.051, -.006, 10),
                           np.array([3, -30, -101, -110, -250, -90, -20, 40, 250, 210]) * .001))
    vel = np.column_stack((np.zeros(10), np.full(10, 1000.),
                           np.array([-40, -40, -40, -40, -1, 40, 40, 40, 5, -40]) * 1000.))
    options = dict(first_prism_exit=ObservationPlane.axial("p1", -.100),
                   negative_mirror_entrance=ObservationPlane.axial("mirror", -.102),
                   second_prism_entry=ObservationPlane.axial("p2", -.026), second_entry_y_m=(-.026, 0.))
    track = SampledTrack(t, pos, vel, TrackEnd(1, StopReason.DURATION, complete=True))
    first = prism.measure_prism_handoff(track, **options)
    assert first.position_m[2] == pytest.approx(-.026)
    assert first.velocity_m_s[2] == 40000.
    second = prism.measure_prism_handoff(
        track, **options, stage="second_prism", p2_reference=ObservationPlane.axial("reference", .033),
        p2_aperture_xy_m=((-0.002, 0.002), (-.032, .003)),
        positive_mirror_bounds_z_m=(.102, .320))
    assert second.time_s > first.time_s
    assert second.angle_rad == pytest.approx(math.atan(1 / 40))
    assert second.turn_time_s > second.time_s
    with pytest.raises(ValueError, match="required signed"):
        prism.measure_prism_handoff(track, **(options | {"second_entry_y_m": (-.004, 0.)}))

def test_detector_incident_crossing_requires_finite_aperture_and_inward_velocity():
    from msdesign.components.multi_reflection_tof.detector import incident_crossing

    time = np.arange(6.)
    pos = np.column_stack((np.zeros(6), [7, 7, 7, 0, 0, 0], [1, -1, 0, 1, -1, -2]))
    velocity = np.column_stack((np.zeros(6), np.zeros(6), [-1, -1, 1, -1, -1, -1]))
    plane = ObservationPlane.axial("detector", 0., half_widths_m=(1., 1.))
    track = SampledTrack(time, pos, velocity, TrackEnd(1, StopReason.DURATION, complete=True))
    hit = incident_crossing(track, plane=plane)
    assert hit.time_s == pytest.approx(3.5)
    assert hit.velocity_m_s[2] < 0


def test_archived_frame_and_signed_focus_after_oa_rotation():
    from msdesign.assemblies.designs.oa_mr.geometry import (
        detector_geometry, oa_placement, observation_planes, prism_geometry,
    )
    from msdesign.components.multi_reflection_tof.detector import detector_focus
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
               mirror_regions=dict(positive=dict(z_min_mm=102., z_max_mm=320.)))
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
    from msdesign.analysis.beam import contact_outcomes
    from msdesign.components.multi_reflection_tof.detector import detector_outcomes
    from msdesign.particles.release import ParticleRelease
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.terminal import BoundaryEvent

    source = ParticleRelease(ion(100, 1), [1, 2, 3, 4], [1]*4, [0]*4, np.zeros((4, 3)), np.zeros((4, 3)))
    plane = ObservationPlane.axial("entrance", 0., "mr", radius_m=.002)
    target = ("mr", "sensor")

    def contact(pid, body):
        hit = None if body is None else BoundaryEvent(4., "electrode", "selection", body)
        return TrackEnd.at_state(pid, StopReason.CONTACT, 4., [0, 0, -.001], [0, 0, -1], boundary=hit)

    ends = [contact(1, target), contact(2, ("other", "sensor")), contact(3, None), contact(4, target)]
    rows = [(pid, 1., plane.center_m, [0, 0, -1], 0, -1, 1) for pid in source.particle_id]
    rows.extend([(4, 2., plane.center_m, [0, 0, 1], 0, 1, 1), (4, 3., plane.center_m, [0, 0, -1], 0, -1, 2)])
    obs = Observation.from_crossings(source, (plane,), rows, ends, method="test")
    assert contact_outcomes(obs, target=target).passed_ids.tolist() == [1, 4]
    opts = dict(plane=plane, target=target, offset_m=.001, depth_atol_m=1e-8, gate_s=(3., 4.))
    detected = detector_outcomes(obs, crossing=1, **opts)
    assert detected.passed_ids.tolist() == [1] and detected.missing_ids.tolist() == [3]
    assert set(detected.failed_ids) == {2, 4}
    assert detector_outcomes(obs, crossing=2, **opts).passed_ids.tolist() == [4]
    assert not detector_outcomes(obs, crossing=1, **dict(opts, gate_s=(0., 3.))).passed_ids.size
