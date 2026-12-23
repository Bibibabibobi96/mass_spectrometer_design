"""Estimate a width on an explicit axis. The caller chooses the clock, window and calibration."""

from math import log, sqrt
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, real64
from .statistics import Tally, bin_indices, tally


class Profile(NamedTuple):
    sample: Tally
    edges: np.ndarray
    density: np.ndarray

    @property
    def centers(self):
        return self.edges[:-1] + .5 * np.diff(self.edges)


def histogram(values, *, weights, edges) -> Profile:
    """Weight per axis unit, including the last right endpoint. Never drop tails implicitly."""
    x, w, edges = array64(values), array64(weights), array64(edges)
    sample = tally(w)
    if x.shape != w.shape or not sample.weight:
        raise ValueError("Bins require aligned weights with positive total")
    bins = bin_indices(x, edges)
    total = np.bincount(bins, weights=w, minlength=len(edges)-1)
    with np.errstate(over="raise", invalid="raise"):
        density = total / np.diff(edges)
    return Profile(sample, immutable(edges), immutable(density))


def _curve(axis, signal):
    x, y = array64(axis), array64(signal)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3 or np.any(x[1:] <= x[:-1]):
        raise ValueError("Require three increasing coordinates aligned with signal")
    return x, y


def level_intervals(axis, signal, *, level):
    """All above-level intervals of the piecewise-linear curve, including isolated touches.

    An open end (None) indicates truncation by the measurement window.
    """
    x, y = _curve(axis, signal)
    level = real64(level)
    mask = y >= level
    bounds = np.flatnonzero(mask[1:] != mask[:-1])
    crossings = list(x[bounds]+(x[bounds+1]-x[bounds])*
                     (level-y[bounds])/(y[bounds+1]-y[bounds]))
    if mask[0]:
        crossings.insert(0, None)
    if mask[-1]:
        crossings.append(None)
    return tuple(zip(crossings[::2], crossings[1::2], strict=True))


def gaussian_density(axis, values, *, weights, bandwidth):
    """Gaussian KDE with explicit kernel sigma in axis units. Preserve the input weight scale."""
    x, data, w = map(array64, (axis, values, weights))
    h = real64(bandwidth)
    if h <= 0 or data.shape != w.shape or not tally(w).weight:
        raise ValueError("Specify positive bandwidth and aligned samples")
    density = np.zeros_like(x)
    _curve(x, density)
    for value, weight in zip(data, w, strict=True):
        density += weight*np.exp(-.5*((x-value)/h)**2)
    return immutable(density/(h*np.sqrt(2*np.pi)))


class Peak(NamedTuple):
    mode: float
    level: float
    left: float
    right: float
    fraction: float

    @property
    def width(self):
        return self.right - self.left

    @property
    def fwhm(self):
        if self.fraction != .5:
            raise ValueError("The chosen fraction is not half maximum")
        return self.width


def peak_width(axis, signal, *, background, fraction) -> Peak:
    """Linear interpolation on one isolated peak above an explicit constant background."""
    x, y = _curve(axis, signal)
    base, fraction = real64(background), real64(fraction)
    top = int(np.argmax(y))
    level = (1-fraction)*base + fraction*float(y[top])
    if not 0 < fraction < 1 or not base < level < y[top] or np.count_nonzero(y == y[top]) != 1:
        raise ValueError("Expected a unique peak above background and a fraction in (0, 1)")
    above = np.flatnonzero(y >= level)
    lo, hi = above[0], above[-1]
    if lo == 0 or hi == len(y)-1:
        raise ValueError("Truncated window, need samples below the chosen level on both sides")
    if (np.any(np.diff(y[:top+1]) < 0) or np.any(np.diff(y[top:]) > 0)
            or y[lo] == y[lo+1] == level or y[hi] == y[hi-1] == level):
        raise ValueError("Multiple peaks or ambiguous crossings, select a single peak or model")

    def crossing(i, j):
        part = (level - y[i]) / (y[j] - y[i])
        return float(x[i] + part * (x[j] - x[i]))

    left, right = crossing(lo-1, lo), crossing(hi+1, hi)
    if not left < x[top] < right:
        raise ValueError("Insufficient coordinate precision for peak width")
    return Peak(float(x[top]), level, left, right, fraction)


def half_height(axis, signal, *, background) -> Peak:
    return peak_width(axis, signal, background=background, fraction=.5)


class PeakPair(NamedTuple):
    positions: tuple[float, float]
    heights: tuple[float, float]
    valley_fraction: float
    split: float
    areas: tuple[float, float]


def peak_pair(axis, signal, *, background):
    """Two resolved local maxima. Window areas split at the valley are not component abundances."""
    x, y = _curve(axis, signal)
    y = y - real64(background)
    peaks = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:])) + 1
    if len(peaks) != 2 or y.min() < 0:
        raise ValueError("Require exactly two distinct maxima and nonnegative corrected signal")
    i, j = peaks
    low = np.min(y[i:j+1])
    valley = np.flatnonzero(y[i:j+1] == low) + i
    a, b = valley[0], valley[-1]
    if (np.any(np.diff(y[:i+1]) < 0) or np.any(np.diff(y[i:a+1]) > 0)
            or np.any(y[a:b+1] != low) or np.any(np.diff(y[b:j+1]) < 0) or np.any(np.diff(y[j:]) > 0)):
        raise ValueError("Ambiguous two-peak window")
    split = .5*(x[a]+x[b])
    areas = np.diff(x)*(.5*y[:-1]+.5*y[1:])
    left, right = areas[:a].sum()+low*(split-x[a]), areas[b:].sum()+low*(x[b]-split)
    return PeakPair((float(x[i]), float(x[j])), (float(y[i]), float(y[j])),
                    float(low/min(y[i], y[j])), float(split), (float(left), float(right)))


def overlap_area(axis, first, second):
    """Integral of the pointwise minimum of two known piecewise-linear profiles."""
    x, a = _curve(axis, first)
    b = array64(second)
    if b.shape != a.shape or min(a.min(), b.min()) < 0:
        raise ValueError("Align two nonnegative signals on one axis")
    low = np.minimum(a, b)
    area = .5*(low[:-1]+low[1:])
    # Correct the trapezoid when the smaller signal switches between nodes.
    d = a-b
    change = np.signbit(d[:-1]) != np.signbit(d[1:])
    l, r = abs(d[:-1][change]), abs(d[1:][change])
    area[change] += .5*l*(r/(l+r))
    return real64(area @ np.diff(x))


def gaussian_fwhm(sigma) -> float:
    """Gaussian model only. This does not measure a sampled peak."""
    s = real64(sigma)
    if s < 0:
        raise ValueError("Negative standard deviation")
    return real64(2 * sqrt(2 * log(2)) * s)


def square_law_resolution(*, effective_time_s, time_fwhm_s) -> float:
    """Narrow-peak time equivalent for a calibrated mass-to-charge ratio proportional to T²."""
    t, width = real64(effective_time_s), real64(time_fwhm_s)
    if min(t, width) <= 0:
        raise ValueError("Flight time and temporal FWHM must be positive")
    return real64(.5 * t / width)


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


def time_width_budget_s(*, effective_time_s, minimum_resolution):
    """Allowable FWHM under the same narrow, local square law as square_law_resolution."""
    t, minimum = real64(effective_time_s), real64(minimum_resolution)
    if min(t, minimum) <= 0:
        raise ValueError("Flight time and resolving power must be positive")
    return real64(.5*t/minimum)
