from dataclasses import replace

import numpy as np
import pytest

from msdesign.analysis.beam import directed_crossings, event_delays, segment_times
from msdesign.analysis.focus import fit_spread, rms_distance
from msdesign.analysis.phase_space import conditional_moments, linear_trend
from msdesign.analysis.population import moments
from msdesign.analysis.sensitivity import mixed_curvature
from msdesign.analysis.uncertainty import error_budget
from msdesign.assemblies.models.reflection_path import reflection_path
from msdesign.assemblies.models.time_focus import arrival_branch
from msdesign.components.ion_mirror.reflection import reflect
from msdesign.compute.coaxial_oa_tof import arrival_slope, joint_focus, translation_fit
from msdesign.fields.drive import PulseDrive, StaticDrive
from msdesign.fields.electric import AxialField, AxialVoltages
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing import trace_axial, trace_axial_reference, trace_field
from msdesign.tracing.terminal import State
from research.oa_time_focus.run import demonstration


def test_repeated_visits_in_one_field():
    species = ion(100, 1)
    speed = np.sqrt(200*species.charge_to_mass_c_kg)
    right = ObservationPlane.axial("entrance", .1, "right")
    left = ObservationPlane("entrance", (0., 0., -.1), "left", normal=(0., 0., -1.))
    # Three visits have six external half legs and three finite times inside the mirrors.
    elapsed = 3*.4/speed
    detector = ObservationPlane.axial("incident", 0., "detector", center_xy_m=(200*elapsed, 0.), radius_m=.001)
    law = reflect(species, energy_v=100, distance_m=(0., .08), potential_v=(0., 160.), order=2)
    visits = [(plane, law.energy_v, law.round_trip_s) for plane in (right, left, right)]
    velocity = np.array([[200., 0., speed], [0., 0., 1.], [0., 0., 0.]])
    path = reflection_path(species, time_s=np.zeros(3), position_m=np.zeros((3, 3)),
                           velocity_m_s=velocity, visits=visits, target=detector, direction=-1)
    assert path.time_s[-1, 0] == pytest.approx(elapsed, abs=1e-16)
    assert abs(path.time_s[-1, 1]) < 1e-22
    slopes = path.translation_slopes({right.key: (0, 0, 1)}, {left.key: (0, 0, 1)}, {detector.key: (0, 0, 1)})
    np.testing.assert_allclose(slopes*speed, [4., -2., -1.])
    assert path.time_s[-1, 2] == pytest.approx(.6/speed**3, rel=1e-12)

    source = ParticleRelease(species=species, time_s=[0.], particle_id=[37], weight=[2.5],
                             position_m=[[0., 0., 0.]], velocity_m_s=velocity[:1])
    field = AxialField.from_potentials((-.18, -.1, .1, .18), (160., 0., 0., 160.))
    trace = trace_field(source, field, planes=(right, left, detector), stop_on=(detector.key, -1),
                        stop_s=1e-4, max_step_s=1e-6)
    events = trace.observation
    measured = segment_times(events, directed_crossings(path.crossings), origin_s="birth")
    assert measured.endpoints[-2] == (right.key, -1, 2)
    np.testing.assert_allclose(measured.duration_s[0].cumsum(), path.time_s[:, 0], rtol=0., atol=1e-15)
    np.testing.assert_allclose(events.position_m, path.position_m[:, 0], rtol=0., atol=1e-11)
    np.testing.assert_allclose(events.velocity_m_s, path.velocity_m_s[:, 0], rtol=0., atol=1e-7)


def test_right_angle_change_of_direction_uses_normal_energy_and_lateral_motion():
    species = ion(100, 1)
    speed = np.sqrt(200*species.charge_to_mass_c_kg)
    normal = np.array([1., 0., 1.])/np.sqrt(2)
    entrance = ObservationPlane("grid", (0., 0., .1), "tilted", normal=normal)
    detector = ObservationPlane("target", (-.15, 0., .17), normal=(-1., 0., 0.), radius_m=.002)
    visit = reflect(species, energy_v=50., distance_m=(0., .08), potential_v=(0., 160.), order=2)
    def ray(plane, w):
        return reflection_path(species, time_s=np.zeros(3), position_m=np.zeros((3, 3)),
                               velocity_m_s=[[0, 0, speed], [0, 0, 1], [0, 0, 0]],
                               visits=[(plane, w, visit.round_trip_s)], target=detector, direction=1)
    path = ray(entrance, 50.)
    delay = 2*speed/np.sqrt(2)/(2000*species.charge_to_mass_c_kg)
    np.testing.assert_allclose(path.time_s[-1], [.25/speed+delay/2, -.25/speed**2+delay/(2*speed),
                                                 .25/speed**3], rtol=2e-14)
    np.testing.assert_allclose(path.velocity_m_s[-1, 0], [-speed, 0., 0.], atol=1e-10)
    assert path.position_m[-1, 0, 2] == pytest.approx(.1+speed*delay/2)
    moved = replace(entrance, center_m=(0., 0., .1001))
    dt = ray(moved, 50.).time_s[-1, 0] - path.time_s[-1, 0]
    slope, = path.translation_slopes({entrance.key: (0, 0, 1)})
    assert dt == pytest.approx(slope*1e-4, abs=1e-19)
    with pytest.raises(ValueError, match="normal energy"):
        ray(entrance, 100.)
    with pytest.raises(ValueError, match="aperture"):
        ray(replace(entrance, radius_m=.01), 50.)


@pytest.mark.parametrize("middle, expected_mm", [(30., 102.8583071), (70., 78.1798242)])
def test_joint_distance_on_the_real_pulse_and_independent_centered_flights(middle, expected_mm):
    options = dict(potentials_v=(100., 70., middle, 0.))
    instrument, source = demonstration(**options)
    trace = instrument.trace(source, tracer=trace_axial, stop_s=60e-6)
    trigger = instrument.drives.channels["oa", "repeller"].start_s
    frame = trace.snapshots_at([trigger], velocity_side="after")
    slopes = arrival_slope(instrument, source, tracer=trace_axial, stop_s=60e-6, base_trace=trace,
                           delta_z_m=1e-6)
    for row, pid in enumerate(frame.particle_ids):
        state = State(trigger, frame.position_m[0, row], frame.velocity_m_s[0, row])
        path = joint_focus(instrument, source.species, state, variable="position", order=3)
        for i, selection in enumerate(directed_crossings(path.crossings)):
            obs = trace.observation.select(**selection)
            j, = np.flatnonzero(obs.particle_id == pid)
            assert obs.time_s[j] == pytest.approx(path.time_s[i, 0], abs=2e-17)
            np.testing.assert_allclose(obs.position_m[j], path.position_m[i, 0], atol=1e-14, rtol=0.)
        # A centered difference retains the cubic term times h squared.
        for key, step in (("coarse", 1e-6), ("fine", .5e-6)):
            predicted = path.time_s[-1, 1] + path.time_s[-1, 3]*step**2
            assert slopes[key][pid] == pytest.approx(predicted, abs=2e-14)
        if pid == 2:
            center = state
            drift = .1 + path.focus_shift.distance_m/2

    assert drift*1e3 == pytest.approx(expected_mm, abs=1e-7)
    tuned, source = demonstration(drift_m=drift, **options)
    focus = joint_focus(tuned, source.species, center, variable="position", order=3)
    assert abs(focus.time_s[-1, 1]) < 1e-17 and focus.time_s[-1, 2] > 0
    check = arrival_slope(tuned, source, tracer=trace_axial_reference, stop_s=60e-6, delta_z_m=1e-6)
    assert abs(check["fine"][2]) < 4e-12
    assert min(abs(check["fine"][i]) for i in (1, 3)) > 1e-5


def test_reject_static_shortcuts_across_switch_or_biased_drift():
    instrument, source = demonstration()
    state = State(2e-6, (.0003525, 0., .002), (235., 0., 0.))
    for key, drive, reason in [
            (("oa", "repeller"), PulseDrive(100., 2e-6, 2.1e-6), "OA switch"),
            (("oa", "exit_grid"), StaticDrive(1.), "Biased drift"),
            (("mirror", "backplate"), PulseDrive(200., 0., 13e-6), "Mirror or drift switch")]:
        point = replace(instrument, drives=instrument.drives.updated({key: drive}))
        with pytest.raises(ValueError, match=reason):
            joint_focus(point, source.species, state, variable="position", order=2)
    with pytest.raises(ValueError, match="OA switch"):
        joint_focus(instrument, source.species, state, variable="birth_time", order=2)


def test_arrival_exactly_at_switch_has_distinct_phase_even_with_identical_zone_list():
    field = AxialVoltages((0., .01), (PulseDrive(1., 1e-6, None), StaticDrive(0.)))
    plane = ObservationPlane.axial("probe", .002)
    branches = []
    for z in (.001001, .001, .000999):
        source = ParticleRelease(species=ion(100, 1), time_s=[0.], particle_id=[1], weight=[1.],
                                 position_m=[[0., 0., z]], velocity_m_s=[[0., 0., 1000.]])
        trace = trace_axial(source, field, planes=(plane,), stop_s=2e-6)
        arrival = trace.observation.select(plane=plane, direction=1)
        branches.append(arrival_branch(trace, arrival)[1][1])
    assert branches[0] != branches[1] and branches[1] != branches[2]


@pytest.mark.parametrize("middle, expected_mm", [(30., 102.63489374787), (70., 75.79334737196)])
def test_finite_bunch_drift_from_moving_the_mirror_and_direct_reflight(middle, expected_mm):
    options = dict(potentials_v=(100., 70., middle, 0.))
    instrument, source = demonstration(**options)
    trace = instrument.trace(source, tracer=trace_axial, stop_s=60e-6)
    snapshot = trace.snapshots_at([2e-6], velocity_side="after")
    settings = dict(motions=[{("mirror", "entrance"): (0, 0, 1)}], lower_m=[-.03],
                    upper_m=[.03], scales_m=[.01], rank_tolerance=1e-9)
    fit = translation_fit(instrument, snapshot, **settings)
    assert fit.rank == fit.free == 1
    assert 100 + 1e3*fit.step[0] == pytest.approx(expected_mm, abs=1e-8)
    with pytest.raises(ValueError, match="complete extraction"):
        translation_fit(instrument, trace.snapshots_at([.1e-6], velocity_side="after"), **settings)
    obs = trace.observation
    detector = obs.select(plane=("detector", "incident"), direction=-1, crossing=1)
    exit = obs.select(plane=("oa", "exit_grid"), direction=1, crossing=1)
    times = detector.time_s[detector.event_rows_in_birth_order()]
    speed = exit.velocity_m_s[exit.event_rows_in_birth_order(), 2]
    optimum = rms_distance(times, 2/speed, weights=source.weight)
    assert optimum.distance_m == pytest.approx(fit.step[0], abs=1e-13)
    rebuilt, _ = demonstration(drift_m=expected_mm/1000, **options)
    actual = rebuilt.trace(source, tracer=trace_axial_reference, stop_s=60e-6).observation
    hit = actual.select(plane=("detector", "incident"), direction=-1, crossing=1)
    np.testing.assert_allclose(hit.time_s[hit.event_rows_in_birth_order()],
                               times + 2*fit.step[0]/speed, atol=1e-15, rtol=0.)
    assert moments(hit.time_s, weights=source.weight[hit.parent_rows]).sigma[0] == pytest.approx(
        fit.bounded_norm, abs=1e-15)
    origins = {3: 1e-6, 1: 0., 2: .5e-6}
    np.testing.assert_array_equal(event_delays(hit, origin_s=origins), hit.tof_s())
    with pytest.raises(ValueError, match="missing ID"):
        event_delays(hit, origin_s={1: 0., 2: .5e-6})


def test_equal_energy_pairs_retain_exact_conditional_delay_through_different_mirrors():
    _, original = demonstration()
    v = np.tile([-100., 100.], 2)
    z = np.repeat([.0015, .0025], 2)
    source = ParticleRelease(species=original.species, time_s=[2e-6]*4, weight=[1., 1., 3., 3.],
                             particle_id=[19, 3, 5, 23], position_m=np.column_stack((0*z, 0*z, z)),
                             velocity_m_s=np.column_stack((0*v+235, 0*v, v)))
    a = 6000*source.species.charge_to_mass_c_kg
    for voltage in (190., 210.):
        device, _ = demonstration(mirror_potentials_v=(0., voltage))
        flight = device.trace(source, tracer=trace_axial_reference, stop_s=60e-6)
        hit = flight.observation.select(plane=("detector", "incident"), direction=-1, crossing=1)
        t = hit.time_s[hit.event_rows_in_birth_order()]
        np.testing.assert_allclose(t[::2]-t[1::2], 200/a, rtol=0., atol=1e-15)
        result = conditional_moments(t, given=z, edges=None, weights=source.weight)
        assert np.sqrt(result.within[0, 0]) == pytest.approx(100/a, abs=1e-15)
        assert result.between[0, 0] > 0


def test_mixed_term_from_independent_directions_matches_paired_corners():
    device, source = demonstration()
    def expansion(z, v, k):
        state = State(2e-6, (0., 0., z), (235., 0., v))
        return joint_focus(device, source.species, state, variable="position", order=3,
                           velocity_gradient_s_inv=k).time_s[-1]
    z, v, k = .002, 120., 1e5
    positive, negative = expansion(z, v, k), expansion(z, v, -k)
    mixed = (positive[2]-negative[2])/(2*k)
    h, b = 1e-5, 1.
    measured = mixed_curvature(steps=(h, b), minus_minus=expansion(z-h, v-b, 0)[0],
                               minus_plus=expansion(z-h, v+b, 0)[0], plus_minus=expansion(z+h, v-b, 0)[0],
                               plus_plus=expansion(z+h, v+b, 0)[0])
    assert abs(mixed) > 1e-12
    np.testing.assert_allclose(measured, mixed, rtol=1e-5, atol=0.)


def test_same_marginals_opposite_correlation_and_nonlinear_conditional_mean():
    z = np.repeat([-1., 0., 1.], 2)
    w = np.repeat([1., 3., 1.], 2)
    for sign in (-1, 1):
        v = sign*2*z + np.tile([-.25, .25], 3)
        trend = linear_trend(z, v, weights=w)
        assert trend == pytest.approx((2*sign, .25))
        x = np.column_stack((z, v))
        budget = error_budget(x, weights=w, coefficients=[2., 1.])
        split = conditional_moments(x, given=z, edges=([-1., -.5, .5, 1.],), weights=w)
        np.testing.assert_allclose(split.within + split.between, moments(x, weights=w).covariance)
        assert split.within[1, 1] == pytest.approx(.25**2)
        assert budget.sigma == pytest.approx(np.hypot((2+trend.slope)*moments(z, weights=w).sigma[0], .25))
    assert linear_trend(z, z*z, weights=w).residual_sigma > 0
    assert conditional_moments(z*z, given=z, edges=None, weights=w).within[0, 0] == 0.
    with pytest.raises(ValueError):
        conditional_moments(z, given=z, edges=([0., 1.],), weights=w)


def test_compensation_keeps_common_shifts_energy_and_bounds_separate():
    r = np.array([-1., 0., 1.])
    response = np.column_stack((r, np.ones(3)))
    for scale in (1., 1e-12):
        def solve(preserve):
            return fit_spread((r+1e4)*scale, response*scale, weights=[1., 2., 1.],
                              lower=[-2., -.25], upper=[2., 1.], scales=[2., .5],
                              rank_tolerance=1e-8, preserve=preserve)
        redundant = solve(None)
        assert redundant.rank == 1 and redundant.free == 2
        frozen = solve([[1., 0.]])
        assert frozen.rank == 0 and frozen.bounded_norm == frozen.initial_norm
        linked = solve([[1., -1.]])
        assert linked.step == pytest.approx((-.25, -.25))
        assert linked.projected_norm < 1e-10*scale
        assert linked.bounded_norm/linked.initial_norm == pytest.approx(.75)
        assert solve(np.eye(2)).free == 0
