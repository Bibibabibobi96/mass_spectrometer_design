"""Linear response, sampling and analog stages. Each operation follows physical wiring."""

from bisect import bisect_left
from dataclasses import replace
from typing import NamedTuple

import numpy as np
from scipy.signal import convolve, lfilter

from ..physics.quantities import array64, gap_exceeded, integer, real64, uniform_step, vector
from ..physics.streams import shared_rng
from ..physics.time import clock
from .acquisition import ReadoutGroup
from .signals import Events, Intervals, Waveform


def pulse_train(time_s, *, hit_times_s, amplitudes, lag_s, response):
    """Linear superposition of a supplied causal impulse response. Zero outside its support."""
    t, hits, a, lag, shape = map(array64, (time_s, hit_times_s, amplitudes, lag_s, response))
    if (t.ndim != 1 or not t.size or np.any(np.diff(t) <= 0)
            or hits.ndim != 1 or hits.shape != a.shape
            or lag.ndim != 1 or len(lag) < 2 or lag[0] < 0 or np.any(np.diff(lag) <= 0)
            or shape.shape != lag.shape):
        raise ValueError("Specify amplitude per hit, increasing clock and response on increasing nonnegative delays")
    signal = np.zeros_like(t)
    for hit, amplitude in zip(hits, a, strict=True):
        window = slice(np.searchsorted(t, hit+lag[0]), np.searchsorted(t, hit+lag[-1], side="right"))
        signal[window] += amplitude*np.interp(t[window]-hit, lag, shape)
    return signal


def gaussian(lag_s, *, peak_s, sigma_s):
    """Dimensionless shape. Declare truncation and normalization through Impulse."""
    peak_s, sigma_s = map(real64, (peak_s, sigma_s))
    if sigma_s <= 0 or peak_s < 0:
        raise ValueError("Require causal peak and positive width")
    return np.exp(-.5*((array64(lag_s)-peak_s)/sigma_s)**2)


def double_exponential(lag_s, *, rise_s, decay_s):
    rise_s, decay_s = map(real64, (rise_s, decay_s))
    if not 0 < rise_s < decay_s:
        raise ValueError("Require a shorter rise than decay time constant")
    t = clock(lag_s)
    if t[0] < 0:
        raise ValueError("Negative response lag")
    return -np.exp(-t/decay_s)*np.expm1(t*(1/decay_s-1/rise_s))


def pulses(events, impulse, time_s):
    """Use every input whose support overlaps this block, including previous packets."""
    if type(events) is not Events or events.charge_c is None:
        raise ValueError("Pulses need discrete charge outputs")
    t = clock(time_s)
    # Use the same represented edge as pulse_train, including the last nonzero knot.
    start = bisect_left(events.time_s, t[0], key=lambda hit: hit+impulse.lag_s[-1])
    stop = np.searchsorted(events.time_s, t[-1], side="right")
    signal = pulse_train(t, hit_times_s=events.time_s[start:stop], amplitudes=events.charge_c[start:stop],
                         lag_s=impulse.lag_s, response=impulse.values)
    return Waveform(events.channel, t, signal, "V" if impulse.unit == "V/C" else "A",
                    scope=events.scope, paths=((*events.response, impulse.scope),))


def capacitive_charge(drive, capacitance_f, *, terminal):
    """Signed coupling coefficient. Finite voltage changes transfer charge, not point peaks."""
    if type(drive) is not Waveform or drive.unit != "V" or drive.aperture_s:
        raise ValueError("Use instantaneous applied volts")
    return Intervals(terminal, drive.time_s[:-1], drive.time_s[1:],
                     real64(capacitance_f)*np.diff(drive.values), "C", scope=drive.scope)


def _analog(wave):
    if type(wave) is not Waveform or wave.unit not in ("V", "A") or wave.aperture_s:
        raise ValueError("Require instantaneous analog samples")


def shape_current(wave, impulse, *, period_s):
    """Convolve a piecewise-linear current and impulse. Supply the full lookback for each block."""
    _analog(wave)
    dt = uniform_step(wave.time_s, period=real64(period_s))
    lag, y = impulse.lag_s, wave.values
    if wave.unit != "A" or lag[-1] > (len(y)-1)*dt:
        raise ValueError("Require current and at least one complete impulse duration")
    # On the joint knots the integrand is quadratic. Integrate each linear current basis exactly.
    k = np.arange(1, int(np.ceil(lag[-1]/dt)))*dt
    x = np.union1d(lag, k[(k > lag[0]) & (k < lag[-1])])
    h = np.interp(x, lag, impulse.values)
    i = np.floor((x[1:]+x[:-1])/(2*dt)).astype(int)
    a, b = x[:-1]/dt-i, x[1:]/dt-i
    right = np.diff(x)/6*((2*a+b)*h[:-1]+(a+2*b)*h[1:])
    left = .5*np.diff(x)*(h[:-1]+h[1:])-right
    kernel = np.bincount(i, left, minlength=i[-1]+2)+np.bincount(i+1, right)
    out = convolve(np.nan_to_num(y), kernel)[:len(y)]
    missing = np.r_[0, np.cumsum(np.isnan(y))]
    j = np.arange(len(y))
    invalid = (j < i[-1]+1) | (missing[(j-i[0]+1).clip(min=0)] != missing[(j-i[-1]-1).clip(min=0)])
    out[invalid] = np.nan
    return replace(wave, values=out, unit="A" if impulse.unit == "1/s" else "V",
                   paths=wave.through(impulse.scope))


def sample(wave, times_s, *, max_gap_s):
    """Linear interpolation within coverage. Exact knots survive adjacent gaps."""
    _analog(wave)
    t, y, z = wave.time_s, wave.values, array64(times_s)
    out = np.interp(z, t, y, left=np.nan, right=np.nan)
    j = np.searchsorted(t, z).clip(0, t.size-1)
    i = np.maximum(0, j-1)
    return np.where((z != t[j]) & gap_exceeded(t[i], t[j], max_gap_s), np.nan, out)


def exposure_mean(wave, start_s, stop_s, *, max_gap_s):
    """Average each aperture locally. Subtract its first sample to preserve a DC level exactly."""
    _analog(wave)
    a, b = array64(start_s), array64(stop_s)
    if a.ndim != 1 or a.shape != b.shape or np.any(b <= a):
        raise ValueError("Require positive, clock-resolved exposure durations")
    t, y = wave.time_s, wave.values
    out = np.full_like(a, np.nan)
    valid = np.flatnonzero((a >= t[0]) & (b <= t[-1]))
    gaps = gap_exceeded(t[:-1], t[1:], max_gap_s)
    for start in range(0, len(valid), 65536):
        rows = valid[start:start+65536]
        first = np.searchsorted(t, a[rows], side="right")-1
        counts = np.searchsorted(t, b[rows])-first
        offsets = counts.cumsum()-counts
        # Each overlapped cell contributes a local trapezoid, clipped at aperture edges.
        r = np.repeat(rows, counts)
        k = np.repeat(first-offsets, counts)+np.arange(len(r))
        left, right = np.maximum(a[r], t[k]), np.minimum(b[r], t[k+1])
        fraction = ((left-t[k])+(right-t[k]))*.5/(t[k+1]-t[k])
        mean = y[k]+fraction*(y[k+1]-y[k])
        mean[gaps[k]] = np.nan
        base = mean[offsets]
        area = (mean-np.repeat(base, counts))*(right-left)
        out[rows] = base+np.add.reduceat(area, offsets)/(b[rows]-a[rows])
    return out


def mix(resource, waves, *, gains, delays_s, time_s, max_gap_s):
    """Linear combination at one actual junction. Keep all source records for diagnostics."""
    if type(resource) is not ReadoutGroup:
        raise ValueError("Specify the installed readout group")
    inputs = resource.ordered(waves, Waveform)
    t = clock(time_s)
    if (gains.keys() != delays_s.keys() or gains.keys() != set(resource.inputs)
            or len({(w.unit, w.scope) for w in inputs}) != 1):
        raise ValueError("Match installed channels, coverage, units, delays and gains before mixing")
    result = np.zeros_like(t)
    for w in inputs:
        delay = real64(delays_s[w.channel])
        if delay < 0:
            raise ValueError("Negative cable delay")
        result += real64(gains[w.channel])*sample(w, t-delay, max_gap_s=max_gap_s)
    paths = tuple(dict.fromkeys(path for w in inputs for path in w.paths))
    return Waveform(resource.name, t, result, inputs[0].unit, scope=inputs[0].scope, paths=paths)


def noise(seed, *, source, sample_group, first, count, rms):
    """White Gaussian noise per sample. Equal source/group/index gives common mode."""
    first, n = integer(first), integer(count)
    if n < 1 or real64(rms) < 0:
        raise ValueError("Specify sample count and nonnegative RMS at the given bandwidth")
    out = np.empty(n)
    for block in range(first//4096, (first+n-1)//4096+1):
        rng = shared_rng(seed, source, sample_group=sample_group, scope="experiment", index=block)
        a, b = max(first, block*4096), min(first+n, (block+1)*4096)
        out[a-first:b-first] = rng.normal(0., rms, b-block*4096)[a-block*4096:]
    return out


class FilterState(NamedTuple):
    channel: tuple[str, str]
    unit: str
    scope: str
    paths: tuple
    last_s: float
    value: float
    period_s: float
    tau_s: float


def lowpass(wave, *, period_s, tau_s, state, stage=None):
    """One-pole sampled filter. Initial scalar is the previous output at one tick before."""
    _analog(wave)
    dt, tau = real64(period_s), real64(tau_s)
    t, y = wave.time_s, wave.values
    paths = wave.through(stage)
    if isinstance(state, FilterState):
        if ((state.channel, state.unit, state.scope, state.paths) != (wave.channel, wave.unit, wave.scope, paths)
                or (state.period_s, state.tau_s) != (dt, tau)):
            raise ValueError("Filter history requires the same physical signal and settings")
        t = np.r_[state.last_s, t]
        state = state.value
    uniform_step(t, period=dt)
    if tau <= 0 or np.isnan(y).any():
        raise ValueError("Need a continuous uniform sample clock and known history")
    b = -np.expm1(-dt/tau)
    out, _ = lfilter([b], [1., b-1.], y, zi=[(1-b)*real64(state)])
    history = FilterState(wave.channel, wave.unit, wave.scope, paths, t[-1], out[-1], dt, tau)
    return replace(wave, values=out, paths=paths), history


def amplifier(wave, *, gain, baseline_v, limits_v=None, noise_v=None, stage=None):
    """Voltage gain or signed transimpedance. Return unclipped values for diagnostics."""
    _analog(wave)
    raw = wave.values*real64(gain)+real64(baseline_v)
    if wave.scope != "hardware" and (limits_v is not None or noise_v is not None):
        raise ValueError("Clipping or adding device noise requires physical inputs")
    if noise_v is not None:
        if array64(noise_v).shape != raw.shape:
            raise ValueError("One noise value per sample")
        raw += noise_v
    ideal = replace(wave, unit="V", values=raw, paths=wave.through(stage))
    if limits_v is None:
        return ideal, ideal
    lo, hi = vector(limits_v, 2)
    if lo >= hi:
        raise ValueError("Reversed clipping limits")
    return replace(ideal, values=raw.clip(lo, hi)), replace(ideal, scope="diagnostic")
