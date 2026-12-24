"""Independent design evaluations and evidence-based comparisons."""

from functools import partial

import numpy as np
import pytest

from msdesign.analysis.search import bisect, bounded_correction, local_search
from msdesign.analysis.selection import Assessment, meets_limit, select
from msdesign.analysis.sensitivity import central_slopes
from msdesign.analysis.uncertainty import equivalent, repeatability, scenarios
from msdesign.components.multipole import round_rods
from msdesign.compute.iteration import iterate
from msdesign.compute.scan import Evaluations, combinations, levels, scan, stratified
from msdesign.fields.drive import StaticDrive
from msdesign.fields.wiring import DriveTable


def test_scan_positions_and_independent_geometry():
    rods = round_rods(2, .004, .004592, 0., .02)
    radii = levels(.004, .005, 2, spacing="linear")
    rules = ("rod_radius", "ratio")
    paired = tuple(combinations(radii, rules, mode="paired"))
    assert len(tuple(combinations(radii, rules, mode="product"))) == 4
    with pytest.raises(ValueError, match="(?i)length"):
        combinations(radii, iter(["ratio"]), mode="paired")
    with pytest.raises(ValueError):
        levels(True, 1, 2, spacing="linear")
    assert levels(1, 100, 3, spacing="log") == pytest.approx((1, 10, 100))
    calls = []

    def measure(case, *, fresh):
        calls.append((case, fresh))
        return tuple(tuple(e.body.placement.translation_m[:2]) for e in case.electrodes)

    def build(request):
        return rods.with_aperture(request[0], keep=request[1]).fixed_section()

    requests = (*paired, (.005, rules[0]), (.004, rules[1]), *paired)
    rows = list(scan(requests, measure, resolve=build, fresh_at=[4]))
    assert [r.reused_from for r in rows] == [None, None, None, 0, None, 1]
    assert [f for _, f in calls] == [False, False, False, True]
    assert rows[1].effective.profile.radius_m == pytest.approx(.005740)
    assert rows[2].effective.profile.radius_m == rods.profile.radius_m == .004592
    assert rows[0].result is rows[3].result and rows[4].result is not rows[0].result
    reverse = list(scan(reversed(requests), measure, resolve=build, reuse=False))
    assert [r.result for r in reversed(reverse)] == [r.result for r in rows]
    with pytest.raises(ValueError):
        list(scan(paired, measure, fresh_at=[2]))
    assert len(calls) == 10

    def lazy_requests():
        yield paired[0]
        raise AssertionError("Candidates expanded prematurely")

    assert next(scan(lazy_requests(), measure, resolve=build, fresh_at=[0])).position == 0


def test_shared_arrival_keeps_the_original_owner_and_independent_control(monkeypatch):
    from concurrent.futures import CancelledError, ThreadPoolExecutor
    from threading import Event
    from time import monotonic, sleep
    from msdesign.compute import scan as scanning

    clock = 0.
    monkeypatch.setattr(scanning, "perf_counter", lambda: clock)

    running, release, cancel = Event(), Event(), Event()
    def measure(value, *, fresh):
        if not fresh:
            running.set()
            assert release.wait(10)
        return object()

    batch = Evaluations(measure, resolve=abs, start=5)
    with ThreadPoolExecutor(3) as pool:
        owner = pool.submit(batch.evaluate, -2)
        try:
            assert running.wait(5)
            waiter = pool.submit(batch.evaluate, 2)
            dropped = pool.submit(batch.evaluate, -2, cancel=cancel)
            deadline = monotonic() + 5
            while batch.progress().waiting != 2 and monotonic() < deadline:
                sleep(.005)
            assert batch.progress().waiting == 2
            clock = 2.
            control = batch.evaluate(2, fresh=True)
            cancel.set()
            with pytest.raises(CancelledError):
                dropped.result(5)
            assert not owner.done()
        finally:
            clock = 3.
            release.set()
        original, other = owner.result(), waiter.result()
    again = batch.evaluate(2)
    assert control.result is not original.result is other.result is again.result
    assert other.reused_from == again.reused_from == 5
    assert 0 < other.wait_s <= other.elapsed_s and other.wall_s == again.wait_s == 0
    p = batch.progress()
    assert (p.requested, p.completed, p.reused, p.measurements, p.fresh, p.cancelled) == (5, 4, 2, 2, 1, 1)
    assert 0 <= p.first_result_s <= p.elapsed_s and p == batch.progress()
    assert p.first_result_s == 2 and p.elapsed_s == original.wall_s == other.wait_s == 3


def test_failed_work_is_not_implicitly_restarted():
    def fail(key, *, fresh):
        raise ValueError("Not resolved")
    batch = Evaluations(fail)
    with pytest.raises(ValueError):
        batch.evaluate(1)
    with pytest.raises(RuntimeError, match="Shared"):
        batch.evaluate(1)
    assert batch.progress().measurements == 1 and batch.progress().failed == 2
    assert batch.progress().first_result_s is None

    from concurrent.futures import CancelledError
    from threading import Event
    cancel = Event()
    def finish(key, *, fresh):
        cancel.set()
        return key
    batch = Evaluations(finish)
    with pytest.raises(CancelledError):
        batch.evaluate(1, cancel=cancel)
    with pytest.raises(CancelledError):
        batch.evaluate(2, cancel=cancel)
    assert batch.evaluate(1).reused_from == 0
    assert batch.progress().measurements == 1 and batch.progress().cancelled == 2


def _voltage(level, *, fresh):
    return (level, fresh)


def _probe(source, field, *, fresh):
    assert not source.weight.flags.writeable and not field.electric_v_m.flags.writeable
    return source.weight, field.electric_v_m


def test_shared_scan_arrays_stay_immutable_in_both_directions():
    from msdesign.execution.local import Local
    from msdesign.execution.resources import Resources
    from msdesign.fields.samples import FieldSample, FieldStatus
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion
    source = ParticleRelease(ion(100, 1), [2**53+1], [2.], [0.], [[0.]*3], [[0.]*3])
    probe = FieldSample(FieldStatus.VALID, [10., 2., 0.])
    with Local(workers=1, each=Resources(1, 256 << 20, 768 << 20),
               available=lambda: Resources(2, 2**30, 2**31)) as local:
        a, b = scan([probe, probe], partial(_probe, source), dispatch=local.run)
    assert a.result is b.result
    for arr in a.result:
        with pytest.raises(ValueError):
            arr.setflags(write=True)


def test_effective_scan_order_durable_sharing_and_fresh_controls(tmp_path):
    from msdesign.execution.local import Local
    from msdesign.execution.resources import Resources
    from msdesign.store.workpoints import LocalResults

    requested = (1.2, 1., -.1, 1.3, .2, 1.)
    spec = tmp_path, "rf", dict(method="round-v1", requested=requested, fresh=[1])
    options = dict(resolve=round, fresh_at=[1], window=3)
    with Local(workers=2, probe=True, each=Resources(1, 256 << 20, 768 << 20),
               available=lambda: Resources(2, 2**30, 2**31), journal=LocalResults(*spec)) as local:
        first = list(scan(requested, _voltage, **options, dispatch=local.run))
        assert [r.reused_from for r in first] == [None, None, None, 0, 2, 0]
        assert local.progress().submitted == 3
    with Local(journal=LocalResults(*spec, continue_existing=True)) as local:
        second = list(scan(requested, _voltage, **options, ordered=False, dispatch=local.run))
        assert local.progress().submitted == 0 and local.progress().recovered == 3
        assert all(r.recovered and r.result == first[r.position].result == (round(r.requested), r.position == 1)
                   for r in second)

    def reverse(method, jobs, *, count):
        assert count <= 3
        return reversed(list(local.run(method, jobs)))

    with Local() as local:
        rows = list(scan(requested, _voltage, **options, ordered=False, dispatch=reverse))
    assert [r.position for r in rows[:3]] == [2, 1, 0]
    assert sorted(r.position for r in rows) == list(range(len(requested)))
    by_index = {r.position: r for r in rows}
    assert by_index[5].result is by_index[0].result
    assert by_index[4].result is by_index[2].result

    def missing(value, *, fresh):
        if value < 0:
            raise ValueError("No measurement")
        return value

    with Local() as local:
        stream = scan([-1, 3, -1, 4], missing, window=2, dispatch=local.run)
        assert next(stream).position == 1 and next(stream).position == 3
        with pytest.raises(ValueError, match="No measurement"):
            next(stream)
        assert local.progress().failed == 1 and local.progress().completed == 2


def test_equivalence_requires_evidence_inside_predeclared_margins():
    limits = (-.2, .1)
    assert equivalent((-.2, .1), allowed=limits)
    assert equivalent((.09, .12), allowed=limits) is None
    assert equivalent((-.4, -.21), allowed=limits) is False
    with pytest.raises(ValueError):
        equivalent((.1, -.1), allowed=limits)


def test_same_channel_name_on_two_instances_and_streaming_batches():
    a, b = ("first", "exit"), ("last", "exit")
    base = DriveTable({a: StaticDrive(0), b: StaticDrive(0)})
    requests = ((a, 4.), (b, 4.), (a, 4.))

    def measure(case, *, fresh):
        key, value = case
        drives = base.updated({key: StaticDrive(value)})
        return tuple(drives.voltages_v(0.).items())

    whole = list(scan(requests, measure))
    split = [*scan(requests[:1], measure), *scan(requests[1:], measure, start=1)]
    assert [r[:4] for r in whole] == [r[:4] for r in split]
    assert [dict(r.result) for r in whole] == [{a: 4, b: 0}, {a: 0, b: 4}, {a: 4, b: 0}]
    assert base.voltages_v(0.) == {a: 0, b: 0}


def test_strata_are_paired_and_reproducible():
    def sample():
        return np.array(list(stratified([(1, 2), (1, 2)], 8, seed=524)))
    np.testing.assert_array_equal(sample(), sample())
    np.testing.assert_array_equal(np.sort(((sample()-1)*8).astype(int), axis=0),
                                  np.repeat(np.arange(8)[:, None], 2, axis=1))


def test_qualification_precedes_comparison_and_keeps_incomplete_candidates():
    rows = [Assessment("measured", (r, t), (t >= .5,), fit=True)
            for r, t in [(100000, .70), (90000, .85), (80000, .60), (120000, .30)]]
    rows.extend([Assessment("measured", (None, 0), (False,)),
                 Assessment("unverified", (150000, .98), reason="off-axis branch changed"),
                 Assessment("failed", reason="not started"),
                 Assessment("incomplete", reason="missing products"),
                 Assessment("invalid_design", reason="intersecting rods")])
    compare = partial(select, rows, directions=("max", "max"))
    assert compare(mode="pareto") == ((0, 1), (3, 4, 8), (5, 6, 7), (0, 1, 2, 3))
    assert compare(mode="priority").front == (0,)
    assert compare(mode="weighted", scales=(1e5, 1), weights=(1, 1)).front == (1,)
    with pytest.raises(ValueError):
        compare(mode="weighted")
    with pytest.raises(ValueError):
        Assessment("failed", (0,), reason="no trajectory")
    with pytest.raises(ValueError):
        Assessment("incomplete", (1,), fit=True, reason="truncated")

    required = partial(meets_limit, direction="min", limit=25000, error=5)
    assert [required(v) for v in (24990, 25000, 25005)] == [False, None, True]
    estimates = [Assessment("measured", (v,), errors=(5,)) for v in (20, 20, 28, 31)]
    minimum = partial(select, mode="single", directions=("min",))
    assert minimum(estimates).front == (0, 1, 2)
    assert minimum([Assessment("measured", (0,), (None,))]).pending == (0,)
    with pytest.raises(ValueError):
        minimum([estimates[0], Assessment("measured", (0,))])


def test_independent_repeats_and_scenarios_are_different_questions():
    opts = dict(independent_ids=[524, 525], reference=[44, 45], reference_ids=[525, 524])
    assert repeatability([46, 47], **opts) == pytest.approx((2, 2, np.sqrt(2), 1))
    for bad in ([524, 524], [524, 526]):
        with pytest.raises(ValueError):
            repeatability([46, 47], **(opts | {"independent_ids": bad}))
    with pytest.raises(ValueError, match="(?i)validation"):
        repeatability([46, 47], used_for_selection=[521, 525], **opts)
    spread = scenarios([98., 42., 65.], weights=[2, 1, 1], passed=[True, False, True])
    assert (spread.minimum, spread.maximum, spread.mean, spread.pass_fraction) == (42, 98, 75.75, .75)
    with pytest.raises(ValueError):
        scenarios([1, 2], weights=[1, 1], passed=[True, None])


def test_joint_response_and_bounded_update():
    h = np.array([.5, .25])
    exact = np.array([[2., 1.], [1., -1.]])
    change = exact*h
    slope = central_slopes(steps=h, minus=-change, plus=change, half_minus=-change/2, half_plus=change/2)
    np.testing.assert_array_equal(slope.fine, exact)
    correction = partial(bounded_correction, residual=[1, -1], lower=[-1, -1], upper=[1, 1],
                         scales=[1, 1], rank_tolerance=1e-8)
    assert correction(slope.fine).point == pytest.approx((0, -1))
    assert correction(np.ones((2, 2))).reason == "rank_deficient"
    ps = bounded_correction([[1e-12], [1e-12]], [-3e-12, -1e-12], lower=[-1.], upper=[1.],
                            scales=[1.], rank_tolerance=1e-8)
    assert ps.point == pytest.approx((1.,))


def test_proposals_resume_only_matching_prefix_and_never_fill_missing_feedback():
    rule = partial(bisect, interval=(0, 2), width=1e-6, residual_tolerance=1e-8)
    calls = []

    def measure(p):
        calls.append(p)
        return Assessment("measured", (p[0]-1,), (p[0] == 1,), fit=True)

    prefix = iterate(rule, use="fit", limit=2, measure=measure)
    assert prefix.reason == "budget_exhausted" and prefix.pending == (1.,)
    resume = partial(iterate, rule, use="fit", limit=3, history=prefix.measurements.items())
    assert resume().reason == "suggested" and len(calls) == 2
    assert resume(measure=measure).reason == "residual_met" and len(calls) == 3
    with pytest.raises(ValueError, match="(?i)histor"):
        resume(history=reversed(prefix.measurements.items()))
    assert rule({(0.,): -1, (1.,): None, (2.,): 1}).reason == "incomplete_bracket"
    step = partial(bisect, interval=(0, 2), width=.01)
    assert iterate(step, use="fit", limit=12, measure=measure).reason == "boundary_resolved"
    local = partial(local_search, start=(1,), bounds=[(0, 2)], steps=[.5], resolution=[.01], direction="min")
    blocked = iterate(local, use="rank", limit=4, measure=lambda _: Assessment("failed", reason="solver"))
    assert blocked.reason == "insufficient_feedback" and len(blocked.measurements) == 1
    poll = partial(local_search, start=(1, 0), bounds=[(0, 2), (-2, 2)], steps=[.5, 1],
                   resolution=[.25, .25], direction="min")
    solved = iterate(poll, use="rank", limit=60, measure=lambda p: Assessment(
        "measured", ((p[0]-.75)**2 + (p[1]+1)**2,)))
    assert solved.reason == "resolution_reached"
    assert solved.measurements[.75, -1].values == (0.,)
