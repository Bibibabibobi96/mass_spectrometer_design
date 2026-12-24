"""Independent controls on observable records, calibration, peaks and exchange."""

from dataclasses import replace
import gzip

import numpy as np
import pytest

from msdesign.analysis import curves
from msdesign.analysis.spectra import attribution, formation, peaks, performance, processing, recovery
from msdesign.analysis.spectra.calibration import (
    Affine, Calibration, Reciprocal, Reference, SquareLaw, Table,
)
from msdesign.measurement.acquisition import Digitizer, Origin, ReadoutGroup, TimeCodes, Timer
from msdesign.measurement.readout import digitize, merge_events, record
from msdesign.measurement.signals import Events, Intervals, Waveform
from msdesign.measurement.spectra import (
    MASS, THOMSON, TIME_ORIGIN, BinnedSpectrum, CentroidSpectrum, SampledSpectrum,
)
from msdesign.physics.quantities import Axis
from msdesign.physics.time import PulseTimes, SampleClock, TickOrigin


A, B = ("detector", "left"), ("detector", "right")
SOURCE = Origin("acquisition", "pulse1", A)
CLOCK = SampleClock(0., .5)
FLIGHT = Axis("flight_time", "s", ("pulse",))


def test_history_coverage_and_competition_precede_selection():
    from msdesign.fields.drive import gated_drive

    p = PulseTimes.from_slots(A, [1, 0, -1, 1], clock=CLOCK)
    assert p.covers(0., .9) and not p.covers(0., 1.) and p.covers(1.5, 1.5)
    with pytest.raises(ValueError):
        gated_drive(p, width_s=.1, on_v=7., off_v=0.)
    z = 2**60
    t = TimeCodes(SOURCE, CLOCK, [z, z+1, z+4], z, z+8)
    p = t.pulse_times(z)
    zero = TickOrigin(CLOCK, z)
    assert p.reference == zero
    with pytest.raises(ValueError, match="reference"):
        gated_drive(p, width_s=.5, on_v=7., off_v=-1.)
    d = gated_drive(p, width_s=.5, on_v=7., off_v=-1., reference=zero)
    np.testing.assert_equal(d.voltage_v([0., .5, 1., 2., 2.5]), [7, 7, -1, 7, -1])
    assert t.window(z+1, z+4)[0] == 1
    with pytest.raises(ValueError):
        t.relative_s(0)
    end = 2**63
    final = TimeCodes(SOURCE, CLOCK, [end-2, end-1], end-2, end)
    np.testing.assert_equal(final.window(end-1, end)[1].ticks, [end-1])
    b = formation.counts(final, [end-2, end-1, np.uint64(end)], origin_tick=end-2, reference="pulse")
    np.testing.assert_equal(b.values, [1, 1])
    np.testing.assert_equal(b.x, [0., .5, 1.])
    packets = [Events(A, [1.9, 3.]), Events(A, [2.1])]
    stream, rows = merge_events(packets)
    np.testing.assert_equal(rows, [0, 2, 1])
    group, timer = ReadoutGroup(B, (A,)), Timer(CLOCK, .5, False)
    all_hits = record(group, [stream], timer, state=None)
    first = record(group, [Events(A, [1.9])], timer, state=None)
    second = record(group, [Events(A, [2.1, 3.])], timer, state=first.state)
    np.testing.assert_equal(all_hits.ticks, np.r_[first.ticks, second.ticks])
    np.testing.assert_equal(all_hits.observed(SOURCE, start=0, stop=8).window(4, 8)[1].ticks, [6])


def test_picosecond_monitor_preserves_large_ticks_and_checks_the_reference():
    k = 10**16
    instrument = SampleClock(0., 1e-12)
    raw = TimeCodes(SOURCE, instrument, [k, k+1], k, k+3)
    p = raw.pulse_times(k)
    zero = TickOrigin(instrument, k)
    slots = PulseTimes.from_slots(A, [1, 1, 0], clock=instrument, first=k, reference=zero)
    np.testing.assert_equal(slots.time_s, [0., 1e-12])
    np.testing.assert_equal(p.time_s, slots.time_s)
    with pytest.raises(ValueError, match="origin"):
        instrument.tick_at(10000.)  # adjacent hardware ticks coincide in absolute seconds
    with pytest.raises(ValueError, match="origin"):
        raw.relative_s(10**15)  # integer delta fits but float seconds cannot resolve it
    edges = [0., 1e-12, 2e-12]

    def histogram(record):
        return formation.counts(record, [k, k+1, k+2], origin_tick=k, reference="monitor", condition="oa")

    later = replace(raw, clock=replace(instrument, epoch_s=1.), origin=replace(SOURCE, record="next"))
    pair = [histogram(raw), histogram(later)]
    assert dict(pair[0].section(0, 1).coordinates)[TIME_ORIGIN] == zero
    with pytest.raises(ValueError, match="Match"):
        formation.combine(pair, method="sum")
    # Only sum over distinct pushes when flight time relative to each trigger is the target.
    pooled = formation.combine(pair, method="sum", along=(TIME_ORIGIN,))
    np.testing.assert_equal(pooled.values, [2, 2])
    assert not pooled.coordinates and len(pooled.origins) == 2
    assert recovery.pulse_matrix(edges, p, [0.], reference=zero).nnz == 2
    options = dict(delays_s={"direct": (0., 0.)}, missing=(), measurement_s=0., numerical_s=0.)
    assert attribution.arrivals(1e-12, p, reference=zero, **options).candidates[0].pulse == 1
    for other in (None, TickOrigin(instrument, k+1), TickOrigin(replace(instrument, epoch_s=1.), k)):
        with pytest.raises(ValueError, match="reference"):
            attribution.arrivals(1e-12, p, reference=other, **options)
        with pytest.raises(ValueError, match="reference"):
            recovery.pulse_matrix(edges, p, [0.], reference=other)


def test_past_starts_gaps_numerical_boundary_and_multiple_paths():
    train = PulseTimes(A, np.arange(-100., 60., 20.), ((-100., 60.),))
    def explain(p, **changes):
        settings = dict(delays_s={"out": (11.6, 137.9)}, missing=(), measurement_s=0., numerical_s=0.)
        return attribution.arrivals(52.4, p, **(settings | changes))
    assert len(explain(train).candidates) == 7
    start = PulseTimes(A, [0., 20., 40.], ((-100., 60.),))
    assert len(explain(start).candidates) == 3
    assert explain(start).status() == "ambiguous"
    p = PulseTimes(A, [20.], ((0., 60.),))
    assert explain(p).status() == "incomplete"
    assert explain(replace(p, coverage_s=train.coverage_s)).status() == "unique"
    assert explain(p, delays_s={"a": (33., 34.)}).status() == "unexplained"
    assert explain(p, delays_s={"a": (32.4, 34.)}, numerical_s=.01).status() == "numerically unresolved"
    edge = PulseTimes(A, [.2], ((.2, 1.),))
    assert attribution.arrivals(1.2, edge, delays_s={"a": (1., 1.)}, missing=(),
                                measurement_s=0., numerical_s=0.).status() == "unique"
    r = explain(p, delays_s={"a": (30., 35.), "b": (31., 33.)})
    assert r.status(by="pulse") == "unique" and r.status(by="branch") == "ambiguous"
    c = explain(p, delays_s={"a": (32.4, 32.4)}).candidates[0]
    fit = Calibration(SquareLaw(2.4, 3.), FLIGHT, (11., 138.), "test", "a", 1, "max", "fit")
    kw = dict(axis=FLIGHT, condition="test", polarity=1, position_method="max")
    np.testing.assert_allclose(c.mass_range(fit, **kw), [100., 100.])
    with pytest.raises(ValueError):
        c.mass_range(replace(fit, branch="b"), **kw)
    pairs = attribution.delay_pairs([1., 2.], [3., 4.], reference_s=0., propagation_s=5., tolerance_s=.1)
    np.testing.assert_equal(pairs, [[0, 1], [1, 0]])


def test_two_periods_can_match_two_disjoint_mixtures():
    def match(periods):
        patterns = {k: {p: np.mod(delays, p) for p in periods}
                    for k, delays in enumerate(([32., 75.], [52., 55.]))}
        return attribution.compatible_patterns(patterns[0], patterns, tolerance={p: [0., 0.] for p in periods})
    assert match([20, 23]) == (0, 1)
    assert match([20, 23, 17]) == (0,)
    assert attribution.compatible_patterns({"t": [1., 2.]}, {1: {"t": [1., 1.]}},
                                           tolerance={"t": [1., 0.]}) == (1,)
    hits = {"sector": [[1., 10.], [2., 20.]]}
    patterns = {"crossed": {"sector": [[1., 20.], [2., 10.]]},
                "paired": {"sector": hits["sector"][::-1]}}
    assert attribution.compatible_patterns(hits, patterns, tolerance={"sector": [.1, 1.]}) == ("paired",)


def test_linear_and_cyclic_recovery_require_observed_support():
    s = SampledSpectrum(FLIGHT, [0, 1, 2], [10, 6, 4], "V", "sample", (SOURCE,))
    opts = dict(evidence="known unit response", nonnegative=True, background=0.)
    r = recovery.recover(s, [[1, 1], [1, 0], [0, 1]], weights=[2, 1, 1], **opts)
    np.testing.assert_allclose(r.values, [6, 4])
    deficient = recovery.recover(s.section(0, 1), [[1, 1]], **opts)
    assert deficient.rank == 1 and np.isinf(deficient.condition)
    np.testing.assert_allclose(deficient.residual, 0., atol=1.e-13)
    p = PulseTimes(A, [0., 1., 4.], ((-4., 5.),))
    a = recovery.pulse_matrix(np.arange(6), p, [0., 2.])
    np.testing.assert_equal(a @ [2., 3.], [2., 2., 3., 3., 2.])
    with pytest.raises(ValueError):
        recovery.pulse_matrix([0., 3.], replace(p, coverage_s=((0., 5.),)), [1.])
    for g in ([1, 1, 0], [0, 0, 1]):
        forward = sum(np.roll(g, i)*v for i, v in enumerate([4., -1., 6.]))
        out = recovery.hadamard(replace(s, values=forward), g, background=0., evidence="cyclic")
        np.testing.assert_allclose(out.values, [4., -1., 6.])
    with pytest.raises(ValueError):
        recovery.hadamard(s, [1, 1, 1], background=0., evidence="missing slots")
    for offset in (0, 2**52):
        gap = replace(s, axis=Axis("time", "s"), x=np.array([0, 1, 3])+offset)
        with pytest.raises(ValueError, match="uniform"):
            recovery.hadamard(gap, [1, 1, 0], background=0., evidence="one missing sample")
        with pytest.raises(ValueError, match="uniform"):
            processing.frequency_spectrum(gap, window="boxcar", scaling="amplitude")
    # Slot identity is independent of the measured drift-time jitter.
    slots = replace(s, axis=Axis("slot", "1"), coordinates=((Axis("drift_time", "s"), [.01, 1.02, 1.99]),))
    code = dict(gate=[1, 1, 0], background=0., evidence="recorded slots")
    decoded = recovery.hadamard(slots, **code)
    assert decoded.observed is slots
    np.testing.assert_allclose(decoded.residual, 0., atol=1e-14)
    with pytest.raises(ValueError, match="consecutive"):
        recovery.hadamard(replace(slots, x=[0, 2, 4]), **code)
    # Losing one opening can yield a different valid code, even with zero residual.
    planned = np.array([1, 1, 1, 0, 1, 0, 0])
    actual = np.array([0, 1, 1, 0, 1, 0, 0])
    measured = replace(s, x=np.arange(7), values=actual)
    wrong = recovery.hadamard(measured, planned, background=0., evidence="wrong code control")
    right = recovery.hadamard(measured, actual, background=0., evidence="recorded code")
    np.testing.assert_allclose(wrong.residual, 0., atol=1.e-14)
    assert not np.allclose(wrong.values, right.values)
    np.testing.assert_allclose(right.values, [1, 0, 0, 0, 0, 0, 0], atol=1.e-14)
    with pytest.raises(ValueError):
        recovery.recover(replace(s, flags=(("clipped", [1]),)), np.eye(3), **opts)
    from scipy.sparse import eye
    big = replace(s, x=np.arange(1024), values=np.ones(1024))
    sparse = recovery.recover(big, eye(1024), **opts)
    assert sparse.rank is sparse.condition is None
    np.testing.assert_allclose(sparse.values, big.values)


def test_measured_ranges_and_independent_updates_keep_gaps():
    assert performance.common_ranges([(1, 10)], [(0, 2), (5, 11)], [(2, 7)]) == ((2., 2.), (5., 7.))
    kw = dict(elapsed_s=2., pushes=10, acquisitions=8, updates=6, yield_total=20)
    r = performance.rates(qualified_by_group=[("a", True), ("b", False)], **kw)
    assert (r.updates_hz, r.independent_hz, r.qualified_hz) == (3., 1., .5)
    with pytest.raises(ValueError):
        performance.rates(qualified_by_group=[("a", True)]*2, **kw)
    assert performance.rates(qualified_by_group=None, **kw).independent_hz is None
    readings = [[0, 0], [0, 1], [10, 10], [60, 60]]
    opts = dict(independent_ids=[1, 2], used_ids=[0], slope=1., offset=0., threshold=.5,
                min_detection=.9, max_false_positive=.1, max_relative_bias=.1, max_cv=.2)
    levels = performance.check_levels([0, 1, 10, 100], readings, **opts)
    np.testing.assert_equal(levels.qualified_rows, [1])
    np.testing.assert_equal(levels.detected_rows, [1, 2])
    readings[0][0] = 1
    assert not performance.check_levels([0, 1, 10, 100], readings, **opts).detected_rows.size
    with pytest.raises(ValueError):
        performance.check_levels([0, 1, 10, 100], readings, **(opts | dict(used_ids=[2])))


def test_observed_clock_uses_no_hidden_slots_losses_or_analog_jitter():
    r = record(ReadoutGroup(("board", "pair"), (A, B)), [Events(A, [.1, 2.]), Events(B, [.2])],
               Timer(CLOCK, 1., False), state=None)
    with pytest.raises(ValueError):
        formation.counts(r, [0, 5], origin_tick=0, reference="pulse")
    hidden = r._replace(accepted=(), losses=())
    for seen in (r, hidden):
        assert seen.observed(SOURCE, start=0, stop=5).ticks.tolist() == [0, 4]
        silent = seen.observed(replace(SOURCE, channel=B), start=0, stop=5)
        assert formation.counts(silent, [0, 5], origin_tick=0, reference="pulse").values.item() == 0
    with pytest.raises(ValueError):
        r.observed(replace(SOURCE, channel=("unknown", "left")), start=0, stop=5)
    d = digitize(Waveform(A, [0., 1., 2.], [.1, 1., .2], "V"), Digitizer(CLOCK, 0., 0., 1., 8),
                 first=1, count=2, max_gap_s=1., jitter_s=[.1, 0.])
    with pytest.raises(ValueError):
        formation.sampled(d, SOURCE, reference="trigger")
    s = formation.sampled(d.codes, SOURCE, reference="trigger")
    relative = formation.sampled(d.codes, SOURCE, reference="trigger", trigger_s=1.)
    assert dict(relative.coordinates)[TIME_ORIGIN] == 1.
    assert d.analog.time_s[0] == .6 and s.x.tolist() == [.5, 1.]
    assert s.values[-1] == 255 and not s.flags and d.overrange[-1] == 1
    with pytest.raises(ValueError):
        formation.sampled(d.analog, SOURCE, reference="trigger")
    flagged = formation.sampled(d.codes, SOURCE, reference="trigger", flags=(("clipped", [1]),))
    assert not flagged.section(0, 1).flags and not replace(s, flags=(("clipped", []),)).flags
    with pytest.raises(ValueError):
        recovery.recover(flagged, np.eye(2), background=0., nonnegative=False, evidence="test")
    with pytest.raises(ValueError):
        formation.sampled(d.codes, replace(SOURCE, channel=B), reference="trigger")


def test_integer_edges_coverage_and_conservation():
    k = 2**60
    r = TimeCodes(SOURCE, CLOCK, [k, k+1, k+2, k+3], k, k+4)
    def histogram(r, end):
        return formation.counts(r, [k, k+1, k+3, end], origin_tick=k-2, reference="pulse")
    b = histogram(r, k+4)
    assert b.values.tolist() == [1, 2, 1] and b.x.tolist() == [1., 1.5, 2.5, 3.]
    part = formation.counts(r, [k+1, k+3], origin_tick=k, reference="pulse")
    assert part.values.item() == 2 and "left=1 right=1" in part.processing[0]
    for bad in (replace(r, overflow=True), replace(r, ticks=r.ticks[:-1], stop=k+3)):
        with pytest.raises(ValueError):
            histogram(bad, k+4)
    assert formation.rebin(b, [1., 2.5, 3.]).values.tolist() == [3, 1]
    with pytest.raises(ValueError):
        formation.rebin(b, [1., 1.25, 3.])
    split = formation.rebin(b, [1., 1.25, 3.], assume_uniform=True)
    assert split.unit == "expected" and split.values.tolist() == [.5, 3.5]
    with pytest.raises(ValueError):
        replace(b, values=[1.5, 1., .5])
    huge = replace(b, values=[2**63-1, 1, 0])
    with pytest.raises(OverflowError):
        formation.rebin(huge, [1., 3.])
    wide = replace(b, x=np.arange(128), values=np.ones(127, dtype=int))
    assert len(wide.section(0, np.int8(127)).x) == 128


def test_scan_uses_individual_exposures_and_explicit_reduction():
    i = Intervals(A, [0., 2.], [1., 4.], [3, 4], "count")
    with pytest.raises(ValueError):
        formation.scan(replace(i, scope="diagnostic"), SOURCE, axis=Axis("voltage", "V"), settings=[1, 2])
    a = formation.scan(i, SOURCE, axis=Axis("drive", "V"), settings=[12., 9.], condition="scan")
    exact = formation.scan(replace(i, values=[2**53+1, 0]), SOURCE, axis=a.axis, settings=a.x)
    assert exact.values.tolist() == [2**53+1, 0]
    with pytest.raises(ValueError):
        replace(i, values=[-1, 0])
    start = a.coordinates[0][0]
    b = replace(a, origins=(Origin("run2", "pulse1", A),), coordinates=((start, [5., 6.]),))
    def pool(s, method):
        return formation.combine(iter((a, s)), method=method, along=(start,))
    with pytest.raises(ValueError):
        formation.combine([a, b], method="sum")
    assert pool(b, "sum").values.tolist() == [6, 8]
    avg = pool(replace(b, values=[4, 5]), "mean")
    assert avg.unit == "expected" and avg.values.tolist() == [3.5, 4.5] and avg.origins == a.origins+b.origins
    rate = pool(b, "rate")
    assert rate.values.tolist() == [3., 2.] and not rate.coordinates
    assert processing.normalize(rate, denominator=3., basis="base peak").values[0] == 1.
    with pytest.raises(ValueError):
        formation.combine([processing.normalize(a, denominator=4., basis="base peak")], method="sum")
    for bad in (a, replace(b, x=[11., 9.]), replace(b, condition="other"),
                replace(b, origins=(replace(SOURCE, channel=B),))):
        with pytest.raises(ValueError):
            pool(bad, "sum")


def test_fit_is_in_time_and_excludes_calibrants_from_the_check():
    refs = [Reference(str(i), "standard", i*i*THOMSON, t, "apex", 1)
            for i, t in enumerate([0., 1., 2.1, 3., 4.], start=0) if i]
    w = [1., 4., 1.]
    fit = Calibration.fit_time(refs[:3], weights=w, axis=FLIGHT, condition="oa", branch="v", evidence="f1")
    slope, intercept = np.polyfit(np.sqrt([r.mass for r in refs[:3]]), [1., 2.1, 3.], 1, w=np.sqrt(w))
    assert fit.relation.zero_s == pytest.approx(intercept)
    assert fit.relation.scale == pytest.approx(slope)
    check = replace(refs[1], observation="new", position=2.)
    assert fit.residuals_ppm([check], independent=True)[0] < 0.
    for row in (refs[0], refs[3], replace(check, method="center")):
        with pytest.raises(ValueError):
            fit.residuals_ppm([row], independent=True)
    assert fit.relation.uncertainty(2., covariance=np.outer([1., 1., 0.], [1., 1., 0.])) == 0.
    labels = attribution.possible_origins([4., 2., 1., 2.], windows_s={"p": (1., 2.), "q": (2., 3.)})
    assert labels == ((), ("p", "q"), ("p",), ("p", "q"))
    locked = fit.lock(check, adjust="zero", valid_s=(4., 5.), evidence="lock")
    assert locked.mass_per_charge(2.) == pytest.approx(check.mass)
    held = replace(check, observation="held")
    assert abs(locked.residuals_ppm([held], independent=True, acquired_s=4.)[0]) < 1.e-8
    for t in (None, 5.):
        with pytest.raises(ValueError, match="drift interval"):
            locked.residuals_ppm([held], independent=True, acquired_s=t)
    s = BinnedSpectrum(FLIGHT, [1., 1.5, 3.], [3, 5], "count", "total", (SOURCE,), "oa", 1)
    density = locked.apply(formation.density(s), branch="v", acquired_s=4.)
    np.testing.assert_allclose(density.values*np.diff(density.x), s.values)
    for branch, t in (("w", 4.), ("v", 5.)):
        with pytest.raises(ValueError):
            locked.apply(s, branch=branch, acquired_s=t)


def test_frequency_position_and_monotone_inverse():
    t = np.arange(64)/64
    wave = SampledSpectrum(Axis("time", "s"), t, 2+np.sin(6*np.pi*t), "V", "sample")
    amp = processing.frequency_spectrum(wave, window="boxcar", scaling="amplitude")
    power = processing.frequency_spectrum(wave, window="boxcar", scaling="power", nfft=128)
    np.testing.assert_allclose(amp.values[[0, 3]], [2., 1.])
    assert power.values.sum() == pytest.approx(np.mean(wave.values**2))
    assert power.x[1] == .5 and amp.x[1] == 1.
    position = Axis("position", "m")
    for law, axis in [(Affine.fit([1., 3.], [5., 2.], weights=[1, 1]), position),
                      (Reciprocal(5., 2.), amp.axis),
                      (Table([1., 2., 3.], [5., 3., 2.], "pchip"), position)]:
        c = Calibration(law, axis, (1., 3.), "sample", "a", -1, "center", "bench")
        x = np.linspace(1., 3., 23)
        np.testing.assert_allclose(c.inverse(c.mass_per_charge(x)), x)
    with pytest.raises(ValueError):
        Calibration(Reciprocal(1., -.75), amp.axis, (1., 3.), "run", "a", 1, "apex", "turn")
    with pytest.raises(ValueError):
        Calibration(SquareLaw(0., 1.), wave.axis, (1., 3.), "run", "a", 1, "apex", "wrong clock")
    irregular = replace(wave, x=[0., 1., 3.], values=[1., 2., 8.])
    assert processing.resample(irregular, [.5, 1., 3.], max_gap=1.).values[0] == 1.5
    with pytest.raises(ValueError):
        processing.resample(irregular, [.5, 2., 3.], max_gap=1.)


def test_peak_conventions_two_components_and_observation_limits():
    x = np.linspace(-6., 6., 241)
    y = np.exp(-.5*x*x)
    s = SampledSpectrum(Axis("delay", "s"), x, y, "V", "sample", (SOURCE,))
    def measure(s):
        return peaks.measure(s, background=0., max_gap=.051, noise=.1)
    m = measure(s)
    picked = peaks.pick(s, [(0, len(x))], position="centroid", background=0., max_gap=.051)
    assert picked.x[0] == m.centroid and picked.values[0] == m.height
    assert m.half.width == pytest.approx(curves.gaussian_fwhm(1.), rel=1e-4)
    assert m.snr == 10 and m.window_area == pytest.approx(np.sqrt(2*np.pi))
    skew = measure(replace(s, values=np.where(x < 0, y, y**.25)))
    assert skew.centroid > skew.apex == 0.
    weak = replace(s, values=y+.12*np.exp(-.5*((x-3.)/.4)**2))
    ids = peaks.candidates(weak, background=0., max_gap=.051, prominence=.02, separation=1.)
    assert len(ids) == 2 and not measure(weak).half
    assert 0 < curves.peak_pair(x, weak.values, background=0.).valley_fraction < 1
    shoulder = replace(s, values=y+.12*np.exp(-.5*((x-.8)/.4)**2))
    assert len(peaks.candidates(shoulder, background=0., max_gap=.051)) == 1
    fit = peaks.fit_gaussians(shoulder, guesses=[(0., 1., 1.), (1., .1, .5)], background="linear", max_gap=.051)
    np.testing.assert_allclose(fit.centers, [0., .8], atol=1e-6)
    assert np.max(abs(fit.residuals)) < 1e-7
    assert not measure(replace(s, flags=(("clipped", [120]),))).height
    assert not measure(replace(s, values=np.where(x == 0., np.nan, y))).window_area
    assert not measure(replace(s, values=(x == 0.).astype(float))).half
    assert not measure(s.section(119, 122)).half
    assert len(processing.smooth(s, points=5, order=2).x) == len(x)-4


def test_blanks_keep_negative_residuals_and_count_independent_searches():
    a = SampledSpectrum(Axis("time", "s"), np.arange(5.), [1., 3., 5., 3., 1.], "V", "sample", (SOURCE,))
    b = replace(a, values=[2.]*5, origins=(replace(SOURCE, record="blank"),))
    with pytest.raises(ValueError):
        processing.net(a, a)
    assert processing.net(a, b)[0] == -1.
    np.testing.assert_allclose(processing.sidebands(a, [(0., 1.), (4., 5.)], linear=True), 1.)
    assert processing.noise_sigma([-1., 0., 1.], method="sd") == 1.
    assert peaks.blank_probability(3., blank_maxima=[1., 2., 3.], independent_ids="abc") == .5
    with pytest.raises(ValueError):
        peaks.blank_probability(3., blank_maxima=[1., 3.], independent_ids="aa")


def test_display_uses_the_original_bins_samples_and_reported_peaks():
    pytest.importorskip("matplotlib")
    from msdesign.visualization import style
    from msdesign.visualization.plots.series import spectrum

    ax = style.figure().subplots()
    a = SampledSpectrum(MASS, [2., 1.], [0., 4.], "V", "sample")
    b = BinnedSpectrum(MASS, [2., 1.5, 1.], [1., 2.], "C", "density")
    c = CentroidSpectrum(MASS, [1.], [4.], "V", "height")
    np.testing.assert_array_equal(spectrum(ax, a, label="Profile", factor=2.).get_xdata(), [4., 2.])
    data = spectrum(ax, b, label="Bins", factor=2.).get_data()
    np.testing.assert_array_equal(data.values, [.5, 1.])
    np.testing.assert_array_equal(spectrum(ax, c, label="Peak").get_segments()[0][-1], [1., 4.])


def test_mzml_profile_centroid_and_compressed_stream(tmp_path):
    pytest.importorskip("pyteomics.mzml")
    pytest.importorskip("psims")
    from psims.validation import validate
    from msdesign.adapters.mzml.reader import LEVEL, RETENTION, read_spectrum, spectra
    from msdesign.adapters.mzml.writer import write_spectra

    s = SampledSpectrum(MASS, np.array([90., 91., 92.])*THOMSON, [0., 7., 0.], "MS:1000131",
                        "sample", (SOURCE,), "bench", -1, coordinates=((LEVEL, 1.), (RETENTION, 12.)))
    c = CentroidSpectrum(MASS, s.x[1:2], [7.], s.unit, "height", (SOURCE,), "bench", -1,
                         coordinates=s.coordinates, processing=("picked",))
    path = tmp_path/"scan.mzML"
    import weakref

    def scans():
        profile = replace(s, values=s.values.copy())
        first = weakref.ref(profile.values)
        yield profile
        del profile
        yield c
        assert first() is None  # The writer released the previous intensity array.

    write_spectra(path, scans(), run="test", count=2, sources=(SOURCE.source,))
    assert validate(str(path))[0]
    hit = read_spectrum(path, "index=1", source="file")
    assert isinstance(hit, CentroidSpectrum) and hit.measure == "height" and hit.polarity == -1
    assert hit.processing == ("picked",) and hit.origins[-1] == SOURCE and hit.condition == "bench"
    with pytest.raises(ValueError):
        peaks.measure(hit, background=0., max_gap=1.)
    with pytest.raises(ValueError):
        write_spectra(tmp_path/"bad.mzML", [replace(s, flags=(("clipped", [1]),))], run="test")
    with pytest.raises(ValueError, match="source identities"):
        write_spectra(tmp_path/"bad.mzML", iter([s]), run="test", count=1, sources=("other",))
    with pytest.raises(ValueError, match="More spectra"):
        write_spectra(tmp_path/"bad.mzML", iter([s, c]), run="test", count=1, sources=(SOURCE.source,))
    assert not (tmp_path/"bad.mzML").exists()
    with pytest.raises(FileExistsError):
        write_spectra(path, [s], run="test")
    gz = tmp_path/"stream.gz"
    gz.write_bytes(gzip.compress(path.read_bytes()))
    a, b = spectra(gz, source="gz")
    assert isinstance(a, SampledSpectrum) and a.coordinates == s.coordinates
    np.testing.assert_allclose(a.x, s.x)
    np.testing.assert_array_equal(b.values, c.values)
