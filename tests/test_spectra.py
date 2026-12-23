"""Independent controls on observable records, calibration, peaks and exchange."""

from dataclasses import replace
import gzip

import numpy as np
import pytest

from msdesign.analysis import curves
from msdesign.analysis.readout import digitize, record
from msdesign.analysis.spectra import formation, peaks, processing
from msdesign.analysis.spectra.calibration import (
    Affine, Calibration, Reciprocal, Reference, SquareLaw, Table, possible_origins,
)
from msdesign.physics.quantities import Axis
from msdesign.physics.signals import (
    Digitizer, Events, Intervals, ReadoutGroup, SampleClock, Timer, Waveform,
)
from msdesign.physics.spectra import (
    MASS, THOMSON, BinnedSpectrum, CentroidSpectrum, Origin, SampledSpectrum, TimeCodes,
)


A, B = ("detector", "left"), ("detector", "right")
SOURCE = Origin("acquisition", "pulse1", A)
CLOCK = SampleClock(0., .5)
FLIGHT = Axis("flight_time", "s", ("pulse",))


def test_observed_clock_uses_no_hidden_slots_losses_or_analog_jitter():
    r = record(ReadoutGroup(("board", "pair"), (A, B)), [Events(A, [.1, 2.]), Events(B, [.2])],
               Timer(CLOCK, 1., False), state=None)
    hidden = r._replace(accepted=(), losses=())
    for seen in (r, hidden):
        assert seen.observed(SOURCE, start=0, stop=5).ticks.tolist() == [0, 4]
        silent = seen.observed(replace(SOURCE, channel=B), start=0, stop=5)
        assert formation.counts(silent, [0, 5], origin_tick=0, reference="pulse").values.item() == 0
    with pytest.raises(ValueError):
        r.observed(replace(SOURCE, channel=("unknown", "left")), start=0, stop=5)
    d = digitize(Waveform(A, [0., 1., 2.], [.1, 1., .2], "V"), Digitizer(CLOCK, 0., 0., 1., 8),
                 first=1, count=2, max_gap_s=1., jitter_s=[.1, 0.])
    s = formation.sampled(d.codes, SOURCE, reference="trigger")
    assert d.analog.time_s[0] == .6 and s.x.tolist() == [.5, 1.]
    assert s.values[-1] == 255 and not s.flags and d.overrange[-1] == 1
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


def test_scan_uses_individual_exposures_and_explicit_reduction():
    i = Intervals(A, [0., 2.], [1., 4.], [3, 4], "count")
    a = formation.scan(i, SOURCE, axis=Axis("drive", "V"), settings=[12., 9.], condition="scan")
    start = a.coordinates[0][0]
    b = replace(a, origins=(Origin("run2", "pulse1", A),), coordinates=((start, [5., 6.]),))
    def pool(s, method):
        return formation.combine([a, s], method=method, along=(start,))
    with pytest.raises(ValueError):
        formation.combine([a, b], method="sum")
    assert pool(b, "sum").values.tolist() == [6, 8]
    avg = pool(b, "mean")
    assert avg.unit == "expected" and avg.values.tolist() == [3., 4.]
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
    assert possible_origins([1., 2., 4.], windows_s={"p": (1., 2.), "q": (2., 3.)}) == (("p",), ("p", "q"), ())
    locked = fit.lock(check, adjust="zero", valid_s=(4., 5.), evidence="lock")
    assert locked.mass_per_charge(2.) == pytest.approx(check.mass)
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
    write_spectra(path, [s, c], run="test")
    assert validate(str(path))[0]
    hit = read_spectrum(path, "index=1", source="file")
    assert isinstance(hit, CentroidSpectrum) and hit.measure == "height" and hit.polarity == -1
    assert hit.processing == ("picked",) and hit.origins[-1] == SOURCE and hit.condition == "bench"
    with pytest.raises(ValueError):
        peaks.measure(hit, background=0., max_gap=1.)
    with pytest.raises(ValueError):
        write_spectra(tmp_path/"bad.mzML", [replace(s, flags=(("clipped", [1]),))], run="test")
    gz = tmp_path/"stream.gz"
    gz.write_bytes(gzip.compress(path.read_bytes()))
    a, b = spectra(gz, source="gz")
    assert isinstance(a, SampledSpectrum) and a.coordinates == s.coordinates
    np.testing.assert_allclose(a.x, s.x)
    np.testing.assert_array_equal(b.values, c.values)
