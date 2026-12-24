"""MR references with closed or independently integrated solutions."""
import math

import numpy as np
import pytest

from msdesign.analysis.beam.passage import dynamic_aperture
from msdesign.analysis.optics.periodic import stability
from msdesign.analysis.optics.transfer import probe_offsets, probe_response, section_maps
from msdesign.assemblies.models import isochronous_drift as drift, mirror_period as mirror
from msdesign.assemblies.models.return_phase import passes_from_track, measure_stripe_phase
from msdesign.assemblies.models.prism_injection import time_front
from msdesign.fields.planar import ParallelSteps
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.axial import speed_scale
from msdesign.physics.kinematics import electrostatic_scale
from msdesign.physics.quantities import Axis
from msdesign.physics.turning import turning_leg
from msdesign.tracing import trace_field
from msdesign.tracing.boundaries import Wall
from msdesign.tracing.motion import SampledTrack
from msdesign.tracing.observations import Observation
from msdesign.tracing.terminal import BoundaryKind, StopReason, TrackEnd


def test_first_accessible_barrier_inside_cell_threshold_and_higher_orders():
    # U = 4 x (1-x) in cell one, then a later barrier. Both nodes are accessible.
    def hill(e):
        return turning_leg([0., 1., 2.], [4., -4., 12.], e, order=4)

    assert hill(.75).distance_m == pytest.approx(.25)
    assert hill(.75).period_series[0] == pytest.approx(math.atanh(math.sqrt(.75))/2)
    assert hill(.9999).period_series[0] > hill(.75).period_series[0]
    assert hill(1.01).cell == 1
    with pytest.raises(ValueError, match="tangent"):
        hill(1.)
    with pytest.raises(ValueError, match="accessible"):
        hill(5.)
    with pytest.raises(ValueError, match="boundary"):
        turning_leg([0., .5, 1.], [2.]*3, 1., order=1)
    # Uniform field from entry. Reduced time is sqrt(E) and A=2 E^(3/2)/3.
    flat = turning_leg([0., 2.], [2., 2.], 1., order=5)
    np.testing.assert_allclose(flat.period_series, [1., .5, -1/8, 1/16, -5/128, 7/256])
    assert flat.reduced_action_m_sqrt_v == pytest.approx(2/3)


def test_asymmetric_oscillator_action_time_series_and_similarity():
    # Two harmonic halves, different curvatures, nonuniform samples.
    z = np.array([-1., -.47, -.11, 0., .09, .28, .53, 1.])
    field = np.where(z < 0, -8*z, -18*z)
    particle = ion(100., -1)
    axis = mirror.sampled_period(z, field, 1., order=4)
    assert axis.turns_m == pytest.approx((-.5, 1/3))
    exact = np.pi/2*(1/2+1/3)
    np.testing.assert_allclose(axis.period_series, (exact, 0., 0., 0., 0.), atol=1e-10)
    assert axis.action_j_s(particle) == pytest.approx(axis.period_s(particle)*abs(particle.charge_c), abs=1e-32)
    assert axis.clearance_m([[-.7, -.4], [.2, .5]]) == pytest.approx((.1, 1/3-.2))
    factors = electrostatic_scale(.6, 4.)
    other = mirror.sampled_period(z*factors.length, field*factors.electric, factors.voltage)
    assert other.period_s(particle)/axis.period_s(particle) == pytest.approx(factors.duration)
    assert other.action_j_s(particle)/axis.action_j_s(particle) == pytest.approx(factors.action)
    with pytest.raises(ValueError, match="positive"):
        electrostatic_scale(1., -1.)


def test_parallel_wall_laplace_solution_vs_independent_particle_flight_and_voltage_probes():
    field = ParallelSteps(.015, (-.08, .06), (160., 0., 130.))
    # Symmetry and negative gradient off the axis.
    p, ex, ez = field.evaluate(.004, .061)
    assert field.evaluate(-.004, .061) == pytest.approx((p, -ex, ez))
    h = 1e-7
    for axis, force in zip(np.eye(2), [ex, ez], strict=True):
        diff = [field.evaluate(*([.004, .061]+side*h*axis))[0] for side in (-1, 1)]
        assert (diff[0]-diff[1])/(2*h) == pytest.approx(force, rel=1e-8)
    particle = ion(100., 1)
    source = ParticleRelease(particle, [7], [1.], [0.], [[0.]*3],
                             [[0., 0., np.sqrt(80.)*speed_scale(particle)]], role="reference")
    trace = trace_field(source, field, duration_s=40e-6, max_step_s=.6e-6,
                        planes=(ObservationPlane.axial("mid", 0.),))
    reference = trace.observation.select(plane="mid", direction=1, crossing=1).time_s[0]
    assert trace.observation.time_s[0] < .47*reference
    errors = []
    for cells in (240, 480, 960):
        z = np.arange(-cells, cells+1)*(.12/cells)
        electric = field.evaluate(0., z)[2]
        axis = mirror.sampled_period(z, electric, 80.)
        errors.append(abs(axis.period_s(particle)/reference-1))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 3e-6
    unit = ParallelSteps(.015, (.06,), (0., 1.)).evaluate(0., z)[2]
    opts = dict(order=3, basis_per_m={"right": unit}, steps_v={"right": .01},
                turning_bands_m=((-0.09, -.07), (.05, .08)))
    diagnostic = mirror.voltage_response(z, electric, 80., [78., 80., 82.], clearance_m=.005, **opts)
    assert diagnostic.change_per_v.fine[1, 0] == 0.
    assert diagnostic.band.relative_remainder[0] != 0.
    np.testing.assert_allclose(*diagnostic.change_per_v, rtol=.01, atol=1e-12)
    with pytest.raises(ValueError, match="margin"):
        mirror.voltage_response(z, electric, 80., [78., 82.], clearance_m=.012, **opts)


def test_slow_phase_uses_local_period_and_excludes_an_earlier_turn():
    # A(E,y)=E/(1+y), E=1+y on the selected orbit. B=1/(1+y).
    def section(e, y):
        return e/(1+y), 1/(1+y)

    options = dict(entry_m=0., turn_m=1., axial_energy_v=1., energy_bounds_v=(.5, 3.),
                   quadrature_order=12)
    orbit = drift.fixed_action_return(section, **options)
    assert orbit.reduced_return_m_v == pytest.approx(2.)
    assert orbit.period_ratio == pytest.approx(10/3)
    assert max(abs(p.action_residual_m_sqrt_v) for p in orbit.sections) < 1e-14
    assert orbit.sections[-1].slow_v == 0.
    with pytest.raises(drift.OutsideBranch, match="Earlier"):
        drift.fixed_action_return(lambda e, y: section(e, y+12*y*(1-y)**2),
                                  check_y_m=(.5,), **options)
    with pytest.raises(drift.OutsideBranch, match="simple"):
        drift.fixed_action_return(lambda e, y: section(e, 1-(1-y)**2), **options)
    assert drift.axial_changes(4., widths_m=(), biases_v=(), shortening_m=.2) == pytest.approx((-.8, -.1))


def test_finite_amplitude_survival_changes_between_directed_returns():
    # A finite launch grid, no inferred source density. Loss planes are ideal acceptance limits.
    field = ParallelSteps(.015, (-.08, .06), (160., 0., 130.))
    species = ion(100., 1)
    speed = speed_scale(species)*np.sqrt(80.)
    steps = np.array([1e-8, speed*species.mass_kg*1e-7])
    probes = probe_offsets(steps)
    x, px = probes.T
    vx = px/species.mass_kg
    zero = np.zeros_like(x)
    source = ParticleRelease(species, np.arange(1, 10), np.ones(9), zero, np.column_stack((x, zero, zero)),
                             np.column_stack((vx, zero, np.sqrt(speed**2-vx**2))))
    walls = tuple(Wall(ObservationPlane(str(i), (i*.001, 0., 0.), normal=(i, 0., 0.)),
                       BoundaryKind.WALL, "absorb") for i in (-1, 1))
    center = ObservationPlane.axial("center", 0.)
    obs = trace_field(source, field, duration_s=67e-6, max_step_s=.58e-6,
                      planes=(center,), boundaries=walls).observation
    for n, accepted in ((1, list(range(1, 10))), (2, [1, 6, 7, 8, 9])):
        outcomes, _ = dynamic_aperture(obs, path=[(center.key, d) for d in (-1, 1)*n],
                                       coordinates=probes, particle_ids=source.particle_id,
                                       edges=[[-s, s] for s in steps], sample_weights=source.weight)
        assert outcomes.passed_ids.tolist() == accepted
        assert len(outcomes.failed_ids) == 9-len(accepted)
    first = obs.select(plane=center, direction=1, crossing=1)
    rows = first.event_rows_in_birth_order()
    measured = np.column_stack((first.position_m[rows, 0], first.velocity_m_s[rows, 0]*species.mass_kg))
    paths = [tuple(obs.direction[obs.particle_id == pid][:2]) for pid in source.particle_id]
    axes = Axis("x", "m"), Axis("px", "kg m/s")
    response = probe_response(axes, axes, settings=probes, measured=measured,
                              branches=paths, evidence=source.particle_id)
    for matrix in response.slopes:
        assert stability(matrix, error=5e-5).status == "unstable"
    np.testing.assert_allclose(*response.slopes, rtol=1e-7)


def test_inverse_curve_fit_controls_width_everywhere_and_exposes_infeasibility():
    biases = (-200., 300.)
    y = np.linspace(0., .1, 6)
    goals = [drift.axial_changes(1000., widths_m=(.005+.02*u, .01-.01*u), biases_v=biases) for u in y]
    changed = drift.scaled_barriers(1000., biases, action_scale=1.1)
    adjusted = drift.axial_changes(1000., widths_m=(.005, .01), biases_v=changed)
    assert adjusted[0] == pytest.approx(1.1*goals[0][0]) and adjusted[1] != pytest.approx(1.1*goals[0][1])
    with pytest.raises(drift.OutsideBranch):
        drift.scaled_barriers(1000., biases, action_scale=10.)
    options = dict(energy_v=1000., biases_v=biases, min_width_m=.003, gap_m=.002,
                   y_m=y, targets=goals, degree=2, knots_m=(0.,)*3+(.1,)*3,
                   tolerances=(1e-6, 1e-9), rank_tolerance=1e-10)
    result = drift.fit_band_edges(lanes_m=((.01, .03), (.04, .06)), **options)
    assert result.fit.rank == result.fit.free == 6 and result.fit.bounded_norm < 1e-8
    for u in (.0, .031, .1):
        widths = [(hi.position_m(u)-lo.position_m(u))[1] for lo, hi in result.edges]
        assert widths == pytest.approx((.005+.02*u, .01-.01*u))
    tight = drift.fit_band_edges(lanes_m=((.01, .014), (.04, .06)), **options)
    assert tight.fit.bounded_norm > 1
    three = dict(options, biases_v=(*biases, 100.))
    many = drift.fit_band_edges(lanes_m=((.01, .03), (.04, .06), (.07, .09)), **three)
    assert many.fit.rank == 6 and many.fit.free == 9
    assert many.fit.bounded_norm < 1e-8
    with pytest.raises(ValueError, match="disjoint"):
        drift.fit_band_edges(lanes_m=((.01, .04), (.041, .06)), **options)


def test_chronological_maps_reject_mixed_paths_and_do_not_repeat_the_first_matrix():
    # Each separate quarter turn is elliptic. Their product stretches one coordinate.
    a = np.array([[0., 2.], [-.5, 0.]])
    b = np.array([[0., 1.], [-1., 0.]])
    data = np.array([np.eye(2), a, b@a])
    settings = probe_offsets([1., 1.])
    axes = Axis("x", "m"), Axis("slope", "1")
    def station(m, paths):
        return probe_response(axes, axes, settings=settings, measured=settings @ m.T,
                              branches=paths, evidence=range(9))
    stations = [station(m, [(1, 5)]*9) for m in data]
    for first, last in zip(stations, stations[1:]):
        coarse, fine = section_maps(first, last, input_scales=[1, 1], state_scales=[1, 1],
                                    rank_tolerance=1e-9, output_atol=[1e-12]*2)
        np.testing.assert_equal(coarse.matrix, fine.matrix)
        assert stability(fine.matrix, error=1e-10).status == "stable"
    assert stability(stations[-1].slopes.fine, error=1e-10).status == "unstable"
    with pytest.raises(ValueError, match="path"):
        station(a, [1]*8+[2])


def test_reentry_requires_a_new_directed_crossing_and_does_not_skip_reversals():
    # A dedicated return plane is crossed three times in the requested direction.
    t = np.linspace(-.1, 5.9, 241)
    zeros = np.zeros_like(t)
    position = np.column_stack((zeros, t, np.sin(np.pi*t)))
    velocity = np.column_stack((zeros, np.ones_like(t), np.pi*np.cos(np.pi*t)))
    track = SampledTrack(t, position, velocity, TrackEnd(8, StopReason.DURATION, complete=True))
    bounds = ((-1.1, -.9), (.9, 1.1))
    options = dict(entrance=ObservationPlane.axial("gate", 0.), direction=1,
                   first_side=1, mirror_regions_m=bounds)
    paths = passes_from_track(track, targets_k=(.5,)*3, **options)
    np.testing.assert_allclose([p.entry_time_s for p in paths], [0., 2., 4.], atol=1e-14)
    assert all(p.particle_id == 8 and p.branch == (1, 1, ()) for p in paths)
    with pytest.raises(ValueError, match="extra"):
        passes_from_track(track, targets_k=(.5,), **options)
    with pytest.raises(ValueError, match="previous"):
        passes_from_track(track, targets_k=(1., .5, .5), **options)
    # A native phase report cannot drop an earlier crossing even when the slow bracket still exists.
    with pytest.raises(ValueError, match="one central"):
        measure_stripe_phase([0., 1., 1.2, 1.5, 2.], [[0., 0., z] for z in (1., -1., -.7, 0., 1.)],
                             [[0., 1., 0.]]*5, ["mr_phase_origin", "mr_fast_turn", "mr_first_slow_turn",
                             "mr_central_plane", "mr_target_k"], [0, 1, 1, 1, 2], [0, 0, 0, 1, 0],
                             target_k=1., mirror_regions_m=bounds)


def test_position_time_front_is_independent_of_parallel_velocity_and_birth_clock():
    times = np.array([1., 2., 3.])*1e-6
    points = [[0., y, 0.] for y in (-.001, 0., .001)]
    source = ParticleRelease(ion(100., 1), [1, 2, 3], [1., 2., 1.], times, points, [[0., 0., 1.]]*3)
    plane = ObservationPlane.axial("exit", 0.)
    rows = [(pid, t+1e-6, p, v, 0, 1, 1) for pid, t, p, v in zip(
        source.particle_id, times, points, source.velocity_m_s, strict=True)]
    ends = [TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=1e-5) for pid in source.particle_id]
    obs = Observation.from_crossings(source, (plane,), rows, ends, method="test")
    selected = obs.select(plane=plane, direction=1, crossing=1)
    tangent = [(0., 1., 0.)]
    assert time_front(selected, tangent=tangent, origin_s=0.).coefficients[0, 1] == pytest.approx(.001)
    assert time_front(selected, tangent=tangent, origin_s="birth").coefficients[0, 1] == pytest.approx(0.)
