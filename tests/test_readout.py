"""Independent physical checks for induction and the actual acquisition order."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.analysis.detection.induction import induced_charge, induced_current
from msdesign.fields.samples import Sensitivity
from msdesign.fields.weighting import Weighting
from msdesign.measurement.acquisition import Digitizer, Discriminator, ReadoutGroup, Timer
from msdesign.measurement.electronics import (amplifier, capacitive_charge, double_exponential, gaussian,
                                              lowpass, mix, noise, pulses, shape_current)
from msdesign.measurement.readout import constant_fraction, digitize, discriminate, integrate, record
from msdesign.measurement.response import ResponseScope
from msdesign.measurement.signals import Events, Impulse, Waveform
from msdesign.model_io import Contents, open_model, save_model
from msdesign.physics.time import SampleClock
from msdesign.tracing.motion import SampledTrack
from msdesign.tracing.terminal import StopReason, TrackEnd


A, B = ("left", "plate"), ("right", "plate")
PAIR = ReadoutGroup(("card", "pair"), (A, B))
SCOPE = ResponseScope("charge", "voltage", (("amp", "gain"),), "linear", "fixture")
CLOCK = SampleClock(.25, .5)


def test_charge_is_signed_and_conserved_without_fabricating_a_final_collection():
    xyz = np.zeros((4, 3))
    xyz[:, 2] = [0., .5, .5, .25]
    v = np.zeros_like(xyz)
    v[:, 2] = [.5, .5, -.25, -.25]
    track = SampledTrack([0., 1., 1., 2.], xyz, v, TrackEnd(9, StopReason.DURATION, complete=True))
    one = Sensitivity(A, "plates", xyz, xyz[:, 2], np.tile([0., 0., -1.], (4, 1)))
    two = Sensitivity(B, "plates", xyz, 1.-one.psi, -one.per_m)

    def charges(s, q=-2., gap=1.):
        return induced_charge(track, s, max_gap_s=gap, charge_c=q).values

    np.testing.assert_array_equal(charges(one), [1., -.5])
    np.testing.assert_array_equal(charges(one)+charges(two), [0., 0.])
    np.testing.assert_array_equal(charges(one, [-2., -2., 1., 1.]), [1., .25])
    assert np.isnan(charges(one, gap=.9)).all()
    for side, value in (("before", 1.), ("after", -.5)):
        current = induced_current(track, one, charge_c=-2., side=side)
        np.testing.assert_array_equal(current.values, [1., value, -.5])
    with pytest.raises(ValueError):
        induced_current(track, one, charge_c=-2.)
    with pytest.raises(ValueError):
        charges(one, [-2., 1., 1., 1.])
    with pytest.raises(ValueError):
        charges(replace(one, positions_m=xyz[::-1]))
    assert current.scope == "selected"
    assert induced_current(track, one, charge_c=-2., side="after", scope="hardware").scope == "hardware"
    with pytest.raises(ValueError, match="complete"):
        induced_current(replace(track, end=replace(track.end, complete=False)), one,
                        charge_c=-2., side="after", scope="hardware")
    dv = Waveform(A, [0., 1., 2.], [0., 20., 0.], "V")
    np.testing.assert_allclose(capacitive_charge(dv, -1e-12, terminal=B).values, [-2e-11, 2e-11])
    assert capacitive_charge(replace(dv, scope="selected"), -1e-12, terminal=B).scope == "selected"


def test_reconstruct_each_measurement_boundary_before_combining_samples():
    pickup = Weighting(PAIR.name, "finite", {A: 1., B: -1.})
    p = np.array([[1., 2., 3.]])
    a = (1., "finite", {A: 2., B: 1.}, (p, [.7], None))
    b = (-1., "finite", {A: 1., B: 2.}, (p, [.4], None))
    assert pickup.combine(a, b).psi[0] == pytest.approx(.3)
    for bad in ((a,), (a, (1., "finite", {A: 1.}, b[-1])), (a, (*b[:3], (p+1., [.4], None))),
                (a, (-1., "other", *b[2:])), (a, (*b[:3], (p, None, p)))):
        with pytest.raises(ValueError):
            pickup.combine(*bad)


def test_pulse_history_delay_and_actual_electronic_order(tmp_path):
    cal = dict(unit="V/C", scope=SCOPE)
    shape = Impulse.normalized([0., 1., 2.], [0., 2., 0.], mode="peak", scale=.6, **cal)
    event = Events(A, [.25, 1.], [1., 1.])
    t = np.arange(16)*.25
    a = pulses(event, shape, t)
    np.testing.assert_array_equal(a.values, np.r_[pulses(event, shape, t[:6]).values,
                                                  pulses(event, shape, t[6:]).values])
    assert a.values.max() == pytest.approx(.75)
    with pytest.raises(ValueError, match="already"):
        pulses(replace(event, response=(replace(SCOPE, start="incident", end="charge"),)), shape, t)
    b = replace(a, channel=B)
    diff = mix(PAIR, [b, a], gains={A: 1., B: -1.}, delays_s={B: .25, A: 0.}, time_s=t, max_gap_s=.25)
    np.testing.assert_allclose(diff.values[1:], np.diff(a.values))
    assert np.isnan(diff.values[0])
    stage = ResponseScope("voltage", "adc", (("postamp", "gain"),), "fixed", "fixture")
    with pytest.raises(ValueError, match="already"):
        amplifier(diff, gain=1., baseline_v=0., stage=replace(stage, effects=SCOPE.effects))
    clipped, raw = amplifier(a, gain=-2., baseline_v=0., limits_v=(-1., 1.), stage=stage)
    assert clipped.values.min() == -1. and raw.values.min() == pytest.approx(-1.5)
    with pytest.raises(ValueError):
        discriminate(raw, Discriminator(.5, .1), max_gap_s=.25, state=None)
    values = dict(wires=PAIR, response=shape, adc=Digitizer(CLOCK, .2, -1., 1., 12),
                  tdc=Timer(CLOCK, .1, True), selection=Discriminator(.4, .2),
                  field=Weighting(A, "vacuum", {A: 1., B: 0.}))
    path = tmp_path/"settings.msd.json"
    save_model(path, Contents(values))
    saved = open_model(path).items
    np.testing.assert_array_equal(saved["response"].values, shape.values)
    for key in values.keys()-{"response"}:
        assert saved[key] == values[key]


def test_response_normalization_and_input_coverage():
    t = np.linspace(0., 10., 201)
    for y in (gaussian(t, peak_s=3., sigma_s=.3), double_exponential(t, rise_s=.1, decay_s=1.)):
        response = Impulse.normalized(t, y, mode="area", scale=-2., unit="1/s", scope=SCOPE)
        current = pulses(Events(A, [0.], [3.]), response, t)
        q, _ = integrate(current, [0.], [10.], max_gap_s=.06, baseline_a=0., initial_c=None)
        assert q.values[0] == pytest.approx(-6.)
    # Triangular impulse with a non-grid peak. A ramp gives area times (t - centroid).
    shape = Impulse([0., .3, 1.], [0., 2., 0.], "V/C", SCOPE)
    ramp = Waveform(A, t, t, "A")
    response = shape_current(ramp, shape, period_s=.05)
    assert np.isnan(response.values[:20]).all()
    np.testing.assert_allclose(response.values[20:], t[20:]-1.3/3, atol=1e-13)
    with pytest.raises(ValueError):
        Impulse.normalized([0., .5, 1.], [1., 0., -1.], mode="area", scale=1., unit="V/C", scope=SCOPE)
    for scope in ("selected", "expectation"):
        v = Waveform(A, t, y, "V", scope=scope)
        with pytest.raises(ValueError):
            discriminate(v, Discriminator(.3, .1), max_gap_s=.1, state=None)
        with pytest.raises(ValueError):
            amplifier(v, gain=1., baseline_v=0., limits_v=(0., .1))


def test_hysteresis_open_edge_and_constant_fraction():
    v = Waveform(A, np.arange(8), [0., 2., 1., 2., 0., 0., 2., 2.], "V")
    s = Discriminator(1.5, .5)
    edge, spans, end = discriminate(v, s, max_gap_s=1., state=None)
    assert list(edge.time_s) == [.75, 5.75] and spans == ((.75, 3.75),) and end.raised_s == 5.75
    first, _, state = discriminate(replace(v, time_s=v.time_s[:3], values=v.values[:3]), s, max_gap_s=1., state=None)
    second, other, final = discriminate(replace(v, time_s=v.time_s[3:], values=v.values[3:]), s,
                                        max_gap_s=1., state=state)
    np.testing.assert_array_equal(np.r_[first.time_s, second.time_s], edge.time_s)
    assert other == spans and final == end
    with pytest.raises(ValueError, match="history"):
        discriminate(Waveform(A, [3.], [0.], "V", paths=((SCOPE,),)), s, max_gap_s=1., state=state)
    for scale in (1., -3.):
        wave = Waveform(B, [0., 1., 2., 3., 4.], scale*np.array([0., 0., 1., 2., 0.]), "V")
        sign = int(np.sign(scale))
        hit = constant_fraction(wave, delay_s=.5, fraction=.5, arm_v=.1*sign, max_gap_s=1., polarity=sign)
        assert list(hit.time_s) == [2.]


def test_physical_competition_precedes_time_quantization_and_selection():
    a, b = Events(A, [0., 1., 2.]), Events(B, [.6])
    timer = Timer(CLOCK, 1., False)
    got = record(PAIR, [b, a], timer, state=None)
    assert got.channels == (A, A, A) and list(got.ticks) == [-1, 1, 3]
    assert got.losses == ((B, 0, "dead"),)
    assert record(PAIR, [b, a], replace(timer, extending=True), state=None).channels == (A, A)
    head = record(PAIR, [Events(A, [0.]), b], timer, state=None)
    tail = record(PAIR, [Events(B, []), Events(A, [1., 2.])], timer, state=head.state)
    assert tail.state == got.state
    for wrong in ([a], [a, got], [a, replace(b, scope="selected")], [a, Events(B, [0.])]):
        with pytest.raises(ValueError):
            record(PAIR, wrong, timer, state=None)
    tie = record(PAIR, [a, Events(B, [0.])], timer, state=None, priority=(B, A))
    assert tie.channels[0] == B
    next_edges = [Events(A, [3.]), Events(B, [3.])]
    assert record(PAIR, next_edges, timer, state=tie.state, priority=(B, A)).channels == (B,)
    with pytest.raises(ValueError, match="history"):
        record(PAIR, next_edges, timer, state=tie.state, priority=(A, B))
    limited = record(PAIR, [Events(A, [.25, .35]), b], Timer(CLOCK, 0., False, 2), state=None)
    assert list(limited.ticks) == [0, 0] and limited.losses == ((B, 0, "capacity"),)


def test_shared_recovery_edge_retains_physical_spacing_across_blocks():
    # Two near-threshold gaps from the returning-ion control. Both encode to tick 5.
    timer = Timer(SampleClock(0., 1e-9), 5.46e-9, False)
    first = record(PAIR, [Events(A, [0.]), Events(B, [])], timer, state=None)
    for gap, expected in ((5.45843e-9, (A, A)), (5.46581e-9, (A, B, A))):
        b = Events(B, [gap])
        all_hits = record(PAIR, [Events(A, [0., 16e-9]), b], timer, state=None)
        last = record(PAIR, [Events(A, [16e-9]), b], timer, state=first.state)
        assert first.channels + last.channels == all_hits.channels == expected
        assert last.state == all_hits.state


def test_sample_clock_aperture_gaps_and_charge_memory():
    v = Waveform(A, [0., 1., 2., 3., 5., 6.], [-1., 1., -1., 1., 0., 0.], "V")
    adc = Digitizer(CLOCK, .5, -.5, .5, 2)
    d = digitize(v, adc, first=0, count=12, max_gap_s=1.)
    np.testing.assert_array_equal(d.codes.values, [0, 3, 3, 0, 0, 3, np.nan, np.nan, np.nan, np.nan, 2, 2])
    assert list(d.overrange[:2]) == [0., 1.]
    narrow = Digitizer(SampleClock(0, 1), 0, np.int8(-100), np.int8(100), np.int8(8))
    levels = Waveform(A, [0, 1, 2], [0, 1, 100], "V")
    np.testing.assert_equal(digitize(levels, narrow, first=0, count=3, max_gap_s=1).codes.values, [128, 129, 255])
    # A constant at a code boundary must not move by a count with the clock epoch.
    samples = SampleClock(0., 1e-10).times(0, 100001)
    dc = Waveform(A, samples, np.full_like(samples, .5), "V")
    converter = Digitizer(SampleClock(.5e-9, 1e-9), .4e-9, 0., 1., 12)
    fixed = digitize(dc, converter, first=0, count=10000, max_gap_s=1.1e-10)
    assert np.all(fixed.codes.values == 2048)
    i = replace(v, unit="A")
    net, charge = integrate(i, [0., .5, 1., 2.], [.5, 1., 1.5, 2.5], max_gap_s=1.,
                            baseline_a=0., initial_c=0., limits_c=(-.1, .1))
    np.testing.assert_allclose(net.mean_current().values, [-.5, .5, .5, -.5])
    assert net.mean_current().scope == "diagnostic" and charge.scope == "hardware"
    np.testing.assert_allclose(charge.values, [-.1, .1, .1, -.1])


def test_absolute_noise_and_filter_state_survive_block_boundaries():
    args = dict(seed=31, source="preamp", sample_group="run", rms=.1)
    y = noise(first=0, count=4231, **args)
    np.testing.assert_array_equal(y, np.r_[noise(first=0, count=117, **args), noise(first=117, count=4114, **args)])
    assert not np.array_equal(y, noise(first=0, count=len(y), **dict(args, source="other")))
    v = Waveform(A, CLOCK.times(0, len(y)), y, "V")
    args = dict(period_s=.5, tau_s=1.)
    full, _ = lowpass(v, state=0., **args)
    a, state = lowpass(replace(v, time_s=v.time_s[:100], values=y[:100]), state=0., **args)
    tail = replace(v, time_s=v.time_s[100:], values=y[100:])
    b, _ = lowpass(tail, state=state, **args)
    np.testing.assert_array_equal(full.values, np.r_[a.values, b.values])
    for changed in (dict(scope="expectation"), dict(scope="selected"), dict(unit="A"), dict(scope="diagnostic")):
        with pytest.raises(ValueError, match="history"):
            lowpass(replace(tail, **changed), state=state, **args)
    with pytest.raises(ValueError, match="history"):
        lowpass(tail, state=state, stage=SCOPE, **args)
