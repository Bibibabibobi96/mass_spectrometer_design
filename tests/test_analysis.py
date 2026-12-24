"""Cross-cutting B5 examples. The measurement and sample definition precede the statistic."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.analysis.beam.acceptance import Outcomes, acceptance_map
from msdesign.analysis.beam.comparison import compare_members
from msdesign.analysis.optics.phase_space import circular_mean, transverse
from msdesign.analysis.beam.population import mean_current_a, transported_charge_c
from msdesign.analysis.statistics import moments
from msdesign.geometry.placement import Placement
from msdesign.particles.release import ParticleRelease
from msdesign.physics.species import ion


def beam():
    return ParticleRelease(ion(40, -2), [2**53+1, 2**53, 7, 42], [1, 2, 0, 7], [0]*4,
                           np.zeros((4, 3)), np.tile([0, 0, 1], (4, 1)))


def test_radius_and_energy_must_coincide_on_one_visit():
    from msdesign.analysis.beam.passage import assess_path
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.physics.kinematics import kinetic_energy_j, speed_m_s
    from msdesign.physics.species import ELEMENTARY_CHARGE_C
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.terminal import StopReason, TrackEnd

    src = beam().batch([42])
    plane = ObservationPlane.axial("gate", 1.)
    visits = [(1., .0005, 120., 1, 1), (2., .002, 110., -1, 1), (3., .002, 100., 1, 2)]
    rows = [(42, t, [r, 0., 1.], [0., 0., d*speed_m_s(src.species, e*ELEMENTARY_CHARGE_C)], 0, d, n)
            for t, r, e, d, n in visits]
    end = TrackEnd(42, StopReason.DURATION, complete=True, stop_s=4.)
    obs = Observation.from_crossings(src, (plane,), rows, [end], method="plane")
    inside = abs(obs.position_m[:, 0]) <= .001
    tuned = abs(kinetic_energy_j(src.species, obs.velocity_m_s)/ELEMENTARY_CHARGE_C-100.) <= 5.
    for mask, expected in ((inside, [42]), (tuned, [42]), (inside & tuned, [])):
        result = assess_path(obs, path=[(plane.key, 1)], accepted=mask, by_s=4.)
        assert result.outcomes.passed_ids.tolist() == expected


def test_scoped_path_tied_events_and_continuous_residence():
    from msdesign.analysis.beam.passage import assess_path, directed_crossings, hold_outcomes, ordered_arrivals
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.snapshots import Snapshots
    from msdesign.tracing.terminal import StopReason, TrackEnd

    src = beam()
    a, b, c, d = src.particle_id
    planes = tuple(ObservationPlane.axial("gate", 1., key) for key in ("A", "B", "monitor"))
    ends = [TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=4) for pid in src.particle_id]
    sequence = [(a, 1, 0, 1), (a, 1, 2, 1), (a, 2, 1, 1), (b, 1, 0, 1), (b, 1, 1, 1),
                (c, 1, 0, 1), (c, 2, 0, -1), (c, 3, 1, 1), (d, 1, 0, 1), (d, 2, 1, 1)]
    obs = Observation.from_crossings(src, planes, [
        (pid, t, [0, 0, 1], [0, 0, sign], i, sign, 1) for pid, t, i, sign in sequence
    ], ends, method="plane")
    path = [(p.key, 1) for p in planes[:2]]
    accepted = obs.particle_id != d
    with pytest.raises(ValueError, match="Simultaneous"):
        ordered_arrivals(src, obs, directed_crossings(path))
    with pytest.raises(ValueError, match="Ambiguous"):
        assess_path(obs, path=[("gate", 1)])
    fixed = obs.select(plane=planes[1], direction=1, crossing=1).reference_release()
    assert fixed.role == "reference" and fixed.state_kind == "crossing"
    np.testing.assert_equal(fixed.time_s, [2, 1, 3, 2])
    with pytest.raises(ValueError):
        fixed.require_population()
    ordered = assess_path(obs, path=path, accepted=accepted, by_s=4)
    assert ordered.matched_rows == ((0, 2), (3,), (5, 7), ())
    assert [g.tolist() for g in ordered.outcomes.groups] == [[a, c], [d], [], [b]]
    strict = assess_path(obs, path=path, strict=True, accepted=accepted)
    assert strict.conflict_rows == (None, None, 6, 8)
    assert [g.tolist() for g in strict.outcomes.groups] == [[a], [c, d], [], [b]]
    assert assess_path(obs, path=path, accepted=accepted).outcomes.pending_ids.tolist() == [d]
    snap = Snapshots(src.batch([d, b, c, a]), [1, 2], [b, a, d, c], np.zeros((2, 4, 3)))
    mask = np.ones((2, 4), bool)
    assert len(hold_outcomes(snap, inside=mask).missing_ids) == 4
    held = hold_outcomes(snap, inside=mask, covered=[[True, False, True, True]], exited_ids=[c])
    with pytest.raises(ValueError, match="motion"):
        ordered.outcomes.combine(held, require="all")
    assert [g.tolist() for g in ordered.outcomes.combine(held, require="all", basis="births").groups] == [
        [], [c, d], [], [a, b]]
    assert ordered.outcomes.combine(held, require="any", basis="births").passed_ids.tolist() == [a, b, c, d]
    from msdesign.tracing.motion import MotionOrigin
    from msdesign.analysis.beam.passage import arrival_outcomes
    original = replace(obs, origin=MotionOrigin(src, "first"))
    with pytest.raises(ValueError, match="terminal"):
        assess_path(original, path=path, end_on=("solver_failure",))
    early = arrival_outcomes(original.select(plane=planes[1], direction=1), by_s=2.)
    late = assess_path(original, path=path, accepted=accepted, by_s=4).outcomes
    assert early.combine(late, require="all").passed_ids.tolist() == [a]
    with pytest.raises(ValueError, match="population"):
        early.combine(replace(late, source=src.shifted(time_s=1e-12), origin=None), require="any", basis="births")
    with pytest.raises(ValueError, match="trials"):
        early.combine(replace(late, origin=MotionOrigin(src, "second")), require="any")


def test_ordered_visits_stop_at_first_branch_and_report_cancellation():
    from msdesign.analysis.motion.history import visit_changes
    from msdesign.analysis.sensitivity import factor_effects

    keys = [(side, n) for n in (1, 2) for side in (+1, -1)]
    visits = visit_changes([0, 1, 2, 3], [1, 6, 3, 9], reference_keys=keys,
                           candidate_keys=keys[:3]+[("wall", 1)])
    assert visits.difference.tolist() == [1, 5, 1] and visits.increments.tolist() == [4, -4]
    assert visits.next_reference == (-1, 2) and visits.next_candidate == ("wall", 1)
    with pytest.raises(ValueError):
        visit_changes([0, 1], [0, 1], reference_keys=[1, 1], candidate_keys=[1, 2])
    effects = factor_effects(baseline=0, first=2, second=3, both=1)
    assert effects.interaction == -4 and effects.first + effects.interaction == -2


def test_same_count_different_members_and_calibrated_current():
    src = beam()
    a, b, c, d = src.particle_id
    matched = compare_members(src, left_ids=[b, a], right_ids=[a, c])
    assert matched.left == (2, 3.) and matched.right == (2, 1.)
    assert matched.only_left_ids.tolist() == [b] and matched.only_right_ids.tolist() == [c]
    assert matched.neither_ids.tolist() == [d] and matched.difference([3, 5], [7, 2]).tolist() == [2]
    with pytest.raises(ValueError):
        mean_current_a(src, particle_ids=[a], duration_s=1.)
    count = replace(src, weight_kind="count", weight_basis="calibrated packet")
    rate = replace(count, weight_kind="rate")
    q = src.species.charge_c
    assert transported_charge_c(count, particle_ids=[a, b]) == 3*q < 0
    assert mean_current_a(count, particle_ids=[b], duration_s=2.) == q
    assert mean_current_a(rate, particle_ids=[b]) == 2*q
    with pytest.raises(ValueError):
        mean_current_a(rate, particle_ids=[b], duration_s=2.)
    with pytest.raises(ValueError):
        transported_charge_c(count, particle_ids=[a, a])


def test_geometric_emittance_drift_rotation_reversal_and_zero_area():
    placement = Placement([[0, 0, 1], [1, 0, 0], [0, 1, 0]], [.1, 0, 0])
    p = np.array([[-1, 0, 0], [1, 0, 0]]*2)*.001
    v = np.array([[-1, 0, 1000]]*2 + [[1, 0, 1000]]*2, float)
    options = dict(weights=np.ones(4), direction=1, min_axial_speed_m_s=1)
    first = transverse(p, v, **options)
    drift = placement.position(p+.002*v)
    result = transverse(placement.local_position(drift), placement.local_vector(placement.vector(v)), **options)
    assert first.x.emittance_m == pytest.approx(1e-6)
    assert result.x.emittance_m == pytest.approx(first.x.emittance_m)
    assert result.statistics.sigma[0] == pytest.approx(np.sqrt(5)*.001)
    assert result.x.twiss == pytest.approx((-2., 5., 1.))
    assert result.y.emittance_m == 0 and result.y.twiss is None
    line = np.zeros((50000, 3))
    line[:, 0] = np.linspace(-.001, .001, len(line))
    focus = transverse(line, [0., 0., 1000.]-200*line, **dict(options, weights=np.ones(len(line))))
    assert focus.x.emittance_m == 0 and focus.x.twiss is None
    # A translated, very narrow beam and a zero-weight outlier still define one line.
    close = [[.1, 0, 0], [.100000001, 0, 0], [1e306, 0, 0]]
    pair = transverse(close, [[0, 0, 2], [.02, 0, 2], [1., 0, 2]], **dict(options, weights=[1, 2, 0]))
    assert pair.x.emittance_m == 0 and pair.x.twiss is None
    reverse = transverse(p, -v, **dict(options, direction=-1))
    np.testing.assert_allclose(reverse.angles_rad, -first.angles_rad)
    for speed in [0, -1, 1]:
        v[0, 2] = speed
        with pytest.raises(ValueError, match="(?i)grazing"):
            transverse(p, v, **options)
    assert moments([3, 5], weights=[1, 1]).rms[0] == pytest.approx(np.sqrt(17))
    assert circular_mean([-.1, .1+2*np.pi], weights=[1, 1]).angle_rad == pytest.approx(0, abs=1e-14)
    assert circular_mean([0., np.pi], weights=[1, 1]).angle_rad is None


def test_conditional_acceptance_distinguishes_measure_beam_and_unresolved_outcomes():
    src = beam()
    a, b, c, d = src.particle_id
    task = Outcomes(source=src, passed_ids=[d], failed_ids=[b], pending_ids=[a], missing_ids=[c])
    totals = task.totals()
    assert totals.bounds == (.7, .8) and totals.missing == (1, 0.)
    with pytest.raises(ValueError):
        replace(task, failed_ids=[d])
    with pytest.raises(ValueError):
        replace(task, missing_ids=[])
    options = dict(particle_ids=[d, b, c, a], edges=[[0, 1, 3]], sample_weights=[1]*4)
    grid = acceptance_map(task, [3, 1, 0, .5], **options)
    assert grid.counts.tolist() == [2, 2] and grid.sample_cells.tolist() == [0, 1, 0, 1]
    assert grid.lower.tolist() == [0., .5] and grid.upper.tolist() == [1., .5]
    assert grid.integral(cell_measures=[1, 2]) == (1., 2.)
    with pytest.raises(ValueError, match="(?i)cover all samples"):
        acceptance_map(task, [4, 1, 0, .5], **options)
    sparse = acceptance_map(task, [[0, 0], [0, 0], [1, 2], [1, 2]],
                            **dict(options, edges=[[0, 1, 2], [0, 1, 2]]))
    assert len(sparse.cells) == 2
    full = replace(task, passed_ids=[d, c, b, a], failed_ids=[], pending_ids=[], missing_ids=[])
    certain = acceptance_map(full, [0]*4, particle_ids=[a, b, c, d], edges=[[-1, 1]],
                             sample_weights=[1e16, 1, 1, 1])
    assert certain.lower[0] == certain.upper[0] == 1.
    with pytest.raises(ValueError, match="(?i)full grid"):
        sparse.integral(cell_measures=[1, 1])


def test_conditional_transfer_counts_holes_missing_support_and_original_weights():
    from msdesign.physics.quantities import Axis

    source = beam()
    a, b, c, d = source.particle_id
    axes = [Axis("x", "m", ("guide", "entry"))]
    task = Outcomes(source=source, passed_ids=[a, c], failed_ids=[b, d], missing_ids=[], pending_ids=[])
    grid = acceptance_map(task, [0., .2, 2., 3.], particle_ids=[a, b, c, d],
                          edges=[[0, 1, 2, 3]], sample_weights=[19, 1, 2, 3], axes=axes)
    target = replace(source, weight=[7, 2, .5, .5])
    options = dict(particle_ids=[b, d, a, c], supported=[True]*4, axes=axes)
    result = grid.coverage(target, [3., 1., 0., -1.], **options)
    assert grid.sample_weights[grid.sample_cells == 0].sum() == grid.weight[0]
    assert result.target_cells.tolist() == [0, 1, -1, -1]
    assert result.cell_weight.tolist() == [7, 2] and result.unsupported == (2, 1.)
    assert result.bounds == pytest.approx((.745, .845))
    with pytest.raises(ValueError, match="axes"):
        grid.coverage(target, [3., 1., 0., -1.], **dict(options, axes=[Axis("x", "mm")]))
    changed = grid.coverage(target, [2., 2., .5, 0.], **dict(options, supported=[False]*4))
    assert changed.bounds == (0., 1.) and not changed.cell_weight.any()
    assert task.reweighted_totals([a, b, c, d], [7, 1, 1, 1/7], basis="incident").bounds == (.7, .7)


def test_windows_use_full_incident_weight_and_shared_elapsed_clock():
    from msdesign.analysis.beam.population import coverage_window, time_utilization

    source = beam()
    ids = source.particle_id[[1, 0, 3]]
    for objective in (dict(minimum_fraction=.8), dict(width=0.)):
        gate = coverage_window(source, [4., 1., 1.], particle_ids=ids, **objective)
        assert gate.lower == gate.upper == 1 and gate.fraction == .8 and gate.rows.tolist() == [1, 2]
    assert coverage_window(source, [4., 1.], particle_ids=ids[:2], minimum_fraction=.4) is None
    boundary = replace(source, weight=[93., 7., 0., 0.])
    assert coverage_window(boundary, [4.], particle_ids=ids[:1], minimum_fraction=.07).fraction == .07
    for weights in ([.3, .6, 0., .1], [1e16, 1., 0., 1.]):
        trial = replace(source, weight=weights)
        full = coverage_window(trial, [1., 2., 3.], particle_ids=ids, minimum_fraction=1.)
        assert full.fraction == 1 and len(full.rows) == 3
    with pytest.raises(ValueError):
        coverage_window(source, [4., 1.], particle_ids=[ids[0]]*2, width=3.)
    assert time_utilization(window_s=(0.,10.), intervals_s=[(5,8),(-1,2),(4,7),(9,12)]) == .7


def test_identical_second_moments_and_phase_projections_can_hide_different_acceptance():
    a = np.array([-1., -1., 1., 1.])
    b = np.array([-np.sqrt(2.), 0., 0., np.sqrt(2.)])
    w = np.ones(4)
    np.testing.assert_allclose(moments(a, weights=w).covariance, moments(b, weights=w).covariance)
    assert a.mean() == b.mean() and (abs(a) < 1.1).sum() == 4 and (abs(b) < 1.1).sum() == 2
    src = replace(beam(), weight=w)
    ids = src.particle_id
    # Both planes transmit half. Their common phase selects the same or disjoint halves.
    def plane(mask):
        return Outcomes(source=src, passed_ids=ids[mask], failed_ids=ids[~mask], pending_ids=[], missing_ids=[])

    x = plane(a > 0)
    for y, expected in ((plane(a > 0), .5), (plane(a < 0), 0.)):
        assert x.totals().bounds == y.totals().bounds == (.5, .5)
        assert x.combine(y, basis="births", require="all").totals().bounds == (expected, expected)


def test_dynamic_aperture_closes_before_later_events_and_keeps_missing_births():
    from msdesign.analysis.beam.passage import directed_crossings, dynamic_aperture, ordered_arrivals
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.terminal import StopReason, TrackEnd

    src = beam().batch([42, 2**53])
    planes = tuple(ObservationPlane.axial("gate", z, name) for name, z in (("a", 1.), ("b", 2.)))
    path = [(p.key, 1) for p in planes]
    rows = [(pid, t, [0, 0, i+1], [0, 0, 1], i, 1, 1) for pid, t, i in
            ((42, 1., 0), (42, 2., 1), (2**53, 3., 1))]
    ends = [TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=4.) for pid in src.particle_id]
    obs = Observation.from_crossings(src, planes, rows, ends, method="plane")
    args = dict(path=path, coordinates=[0, 0], particle_ids=src.particle_id, edges=[[-1, 1]], sample_weights=[1, 2])
    known, cells = dynamic_aperture(obs, by_s=2., **args)
    assert known.failed_ids.tolist() == [2**53] and cells.lower[0] == cells.upper[0] == 1/3
    with pytest.raises(ValueError, match="upstream"):
        dynamic_aperture(obs, by_s=3., **args)
    partial = replace(obs, ends=(ends[0], replace(ends[1], complete=False)))
    result, cells = dynamic_aperture(partial, by_s=3., **args)
    assert result.missing_ids.tolist() == [2**53] and (cells.lower[0], cells.upper[0]) == (1/3, 1.)
    with pytest.raises(ValueError, match="incomplete"):
        ordered_arrivals(src, partial, directed_crossings(path))


def test_ordered_clock_matching_and_compensating_segment_errors():
    from msdesign.analysis.beam.passage import segment_times
    from msdesign.analysis.beam.comparison import first_difference
    from msdesign.analysis.motion.history import flight_changes
    from msdesign.analysis.uncertainty import error_budget
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.tracing.observations import Observation
    from msdesign.tracing.terminal import BoundaryEvent, StopReason, TrackEnd

    src = beam()
    planes = tuple(ObservationPlane.axial("exit", z, instance) for instance, z in (("a", 1.), ("b", 2.)))
    path = [dict(plane=p.key, direction=1, crossing=1) for p in planes]

    def observe(shift):
        ends = tuple(TrackEnd(i, StopReason.PLANE, complete=True, stop_s=5.) for i in src.particle_id)
        rows = [(pid, j+1., [0, 0, 1], [0, 0, 1], 0, 1, 1) for j, pid in enumerate(src.particle_id)]
        rows.extend((pid, 5., [shift, 0, 2], [0, 0, 1], 1, 1, 1) for pid in src.particle_id[::-1])
        return Observation.from_crossings(src, planes, rows, ends, method="test")
    obs = observe(0.)
    from msdesign.analysis.motion.history import flight_refinement
    coarse, fine = observe(.04), replace(observe(.01), directions=(1, -1))
    assert flight_refinement([4,2,1], [.04,.01,.0025], observations=(coarse, fine, obs)).observed_order == pytest.approx(2)
    for reason in (StopReason.UNKNOWN, StopReason.CONTACT, StopReason.DOMAIN_EXIT, StopReason.DURATION,
                   StopReason.PLANE):
        unresolved = replace(obs, ends=tuple(TrackEnd(i, reason, complete=True) for i in src.particle_id))
        with pytest.raises(ValueError, match="(?i)branch"):
            flight_refinement([4, 2, 1], [16., 4., 1.], observations=(unresolved,)*3)
    ends_only = Observation.from_ends(src, obs.ends, method="test")
    with pytest.raises(ValueError, match="(?i)branch"):
        flight_refinement([2, 1], [1., 1.], observations=(ends_only, ends_only))
    with pytest.raises(ValueError, match="(?i)filtering"):
        flight_refinement([2,1], [1.,1.], observations=(obs, obs.select(**path[0])))
    with pytest.raises(ValueError, match="(?i)actual stop time"):
        flight_changes(obs, fine)

    def finished(pop, offset, stop=6.):
        events = [(pid, j+1.+offset, [0, 0, 1], [0, 0, 1], 0, 1, 1)
                  for j, pid in enumerate(src.particle_id)]
        ends = [TrackEnd.at_state(pid, StopReason.DURATION, stop, [offset, 0, z], [0, 0, 1])
                for pid, z in zip(pop.particle_id, pop.weight, strict=True)]
        return Observation.from_crossings(pop, planes, events, ends, method="test")

    left = finished(src, 0.)
    right = finished(src.batch(src.particle_id[::-1]), .125)
    change = flight_changes(left, right)
    np.testing.assert_array_equal(change.crossing_time_s, .125)
    np.testing.assert_array_equal(change.stop_distance_m, .125)
    with pytest.raises(ValueError, match="(?i)branch"):
        flight_changes(left, finished(src, 0., 7.))

    def exit_at(side):
        event = BoundaryEvent(6., "outer", "domain", ("box", side))
        end = replace(left.ends[0], reason=StopReason.DOMAIN_EXIT, boundary=event)
        return replace(left, ends=(end, *left.ends[1:]))

    assert flight_changes(exit_at("z+"), exit_at("z+")).stop_time_s[0] == 0.
    with pytest.raises(ValueError, match="(?i)branch"):
        flight_changes(exit_at("z+"), exit_at("x+"))
    reflected = BoundaryEvent(4., "wall", "model", ("box", "side"), reflected=True)
    earlier = replace(left.ends[0], reason=StopReason.DOMAIN_EXIT, boundary=reflected)
    unresolved = replace(left, ends=(earlier, *left.ends[1:]))
    with pytest.raises(ValueError, match=str(src.particle_id[0])):
        flight_changes(unresolved, unresolved)

    segments = segment_times(obs, path, origin_s="birth")
    assert segments.duration_s.tolist() == [[1, 4], [2, 3], [3, 2], [4, 1]]
    budget = error_budget(segments.duration_s, weights=segments.weights, coefficients=[1, 1])
    assert budget.variances.sum() > 0 and budget.sigma == pytest.approx(0., abs=1e-14)
    assert budget.covariance_terms.sum() == pytest.approx(-budget.variances.sum())
    unequal = error_budget([[2, 1], [4, 3], [1e308, 1e308]], weights=[1, 3, 0], coefficients=[2, -1])
    assert unequal.sigma == pytest.approx(np.sqrt(.75))
    limits = dict(time_atol_s=0, position_atol_m=.01, velocity_atol_m_s=0)
    assert first_difference(obs, observe(.005), path, **limits) is None
    diff = first_difference(obs, observe(.03), path, **limits)
    assert diff.endpoint == (("b", "exit"), 1, 1)
    np.testing.assert_array_equal(diff.position_ids, src.particle_id)
    assert not diff.time_ids.size and not diff.velocity_ids.size
    with pytest.raises(ValueError):
        segment_times(obs, path, origin_s=2.)


def test_sampling_units_and_step_trend_are_separate():
    from msdesign.analysis.uncertainty import cluster_mean_interval, refinement, repeatability, wilson_interval
    assert wilson_interval(successes=0, independent_trials=10, confidence=.95) == pytest.approx((0, .2775328))
    with pytest.raises(ValueError):
        wilson_interval(successes=8, independent_trials=9.5, confidence=.95)
    assert repeatability([3., 5.], independent_ids=[4, 5]) == pytest.approx((2, 4., np.sqrt(2), 1.))
    options = dict(confidence=.95, resamples=200, seed=524)
    a, b = 2**53, 2**53+1
    # Repeated observations of each root stay together in each draw.
    interval = cluster_mean_interval([0., 1., 1., 0.], weights=[1]*4, independent_ids=[a, a, b, b], **options)
    assert interval == (.5, .5)
    with pytest.raises(ValueError, match="(?i)independent groups"):
        cluster_mean_interval([0., 1.], weights=[1, 1], independent_ids=[a, a], **options)
    assert refinement([4, 2], [1.2, 1.4]).observed_order is None
    assert refinement([4, 2, 1], [1., 2., 1.5]).observed_order is None
    assert refinement([4, 2, 1], [16., 4., 1.]).observed_order == pytest.approx(2)
    assert refinement([4, 2, 1], [16., 4., 1.], resolution=3.).observed_order is None
    assert refinement([4, 2, 1], 1.+np.spacing(1.)*np.array([3,1,0])).observed_order is None


def test_hit_train_is_not_a_histogram_or_measured_resolution():
    from msdesign.analysis.curves import half_height, time_width_budget_s
    from msdesign.measurement.electronics import pulse_train
    t = np.arange(10.)
    pulses = dict(hit_times_s=[2., 2., 6.], amplitudes=[1., 2., 2.], lag_s=[0, 1, 2], response=[0, 1, 0])
    signal = pulse_train(t, **pulses)
    assert signal.tolist() == [0, 0, 0, 3, 0, 0, 0, 2, 0, 0]
    with pytest.raises(ValueError, match="(?i)peaks"):
        half_height(t, signal, background=0)
    assert half_height(t[:6], signal[:6], background=0).fwhm == 1.
    assert time_width_budget_s(effective_time_s=20e-6, minimum_resolution=1e4) == pytest.approx(1e-9)
    with pytest.raises(ValueError):
        pulse_train(t, **dict(pulses, lag_s=[-1, 0, 1]))


def test_narrower_by_selection_only_and_unavailable_common_width():
    from msdesign.analysis.beam.comparison import compare_spread
    from msdesign.analysis.beam.population import particle_rate

    src = replace(beam(), weight_kind="count", weight_basis="incident ions")
    a, b, _, d = src.particle_id
    paired = compare_spread(src, left_ids=[b, d, a], left=[10., 50., 9.],
                           right_ids=[a, b], right=[10., 11.])
    assert paired.members.only_left_ids.tolist() == [d]
    assert paired.left_sigma > paired.right_sigma
    assert paired.left_common_sigma == paired.right_common_sigma == paired.right_sigma
    assert particle_rate(src, particle_ids=[a, b], duration_s=.2) == 15.
    lost = compare_spread(src, left_ids=[d], left=[4.], right_ids=[], right=[])
    assert lost.left_sigma == 0. and lost.right_sigma is lost.left_common_sigma is None


def test_asymmetric_tail_secondary_peak_area_and_bandwidth():
    from msdesign.analysis.curves import gaussian_density, half_height, peak_pair, peak_width, overlap_area

    x = np.arange(7.)
    peak = peak_width(x, [0., 1., 5., 4., 3., 1., 0.], background=0., fraction=.05)
    assert peak.width == 5.5 and peak.mode-peak.left < peak.right-peak.mode
    with pytest.raises(ValueError):
        _ = peak.fwhm
    for ratio in (1., 10., 1000.):
        y = [0., ratio, .5, .2, .2, 1., 0.]
        with pytest.raises(ValueError):
            half_height(x, y, background=0.)
        pair = peak_pair(x, y, background=0.)
        assert pair.heights == (ratio, 1.) and pair.positions == (1., 5.)
        assert pair.split == 3.5 and pair.valley_fraction == .2
        assert sum(pair.areas) == pytest.approx(sum(y))
    assert overlap_area([0., 1., 2.], [1, 0, 0], [0, 1, 0]) == .25
    with pytest.raises(ValueError):
        peak_pair(x, [0, 1, 2, 3, 2, 1, 0], background=0.)
    axis = np.linspace(-6, 6, 241)
    def density(h):
        return gaussian_density(axis, [-1., 1.], weights=[1., 1.], bandwidth=h)
    assert peak_pair(axis, density(.5), background=0.).valley_fraction < .3
    assert half_height(axis, density(1.5), background=0.).mode == 0.


def test_mass_calibration_independent_point_and_ambiguous_origins():
    from msdesign.analysis.spectra.attribution import possible_origins
    from msdesign.analysis.spectra.calibration import SquareLaw, equivalent_resolution
    from msdesign.analysis.curves import square_law_resolution

    masses = np.array([ion(m, z).mass_kg/abs(ion(m, z).charge_c) for m, z in [(25, 1), (200, 2), (225, -1)]])
    fit = SquareLaw.fit(masses[:2], [12e-6, 22e-6], weights=[1., 1.])
    assert fit.zero_s == pytest.approx(2e-6, abs=1e-19)
    assert fit.inverse(masses[2]) == pytest.approx(32e-6, abs=1e-18)
    np.testing.assert_allclose(fit.mass_per_charge([12e-6, 22e-6, 32e-6]), masses, rtol=2e-15)
    slope = 2*30e-6/fit.scale**2
    assert equivalent_resolution(value=masses[2], slope=slope, width=1e-9) == pytest.approx(
        square_law_resolution(effective_time_s=30e-6, time_fwhm_s=1e-9))
    assert equivalent_resolution(value=9., slope=-3., width=.1) == pytest.approx(30.)
    for invalid in ([2e-6, 1e-6], [3e-6, 3e-6]):
        with pytest.raises(ValueError):
            SquareLaw.fit(masses[:2], invalid, weights=[1, 1])
    with pytest.raises(ValueError):
        fit.mass_per_charge(fit.zero_s)
    earlier, later = ("heavy", 19, 1), ("light", 20, 2)
    candidates = possible_origins([11., 12., 13., 20.], windows_s={earlier: (11., 12.), later: (12., 13.)})
    assert candidates == ((earlier,), (earlier, later), (later,), ())
