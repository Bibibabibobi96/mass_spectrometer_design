"""Estimate a width on an explicit axis. The caller chooses the clock, window and calibration."""

from math import log, sqrt
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, real64
from .population import Tally, bin_indices, tally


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


class Peak(NamedTuple):
    mode: float
    level: float
    left: float
    right: float

    @property
    def fwhm(self):
        return self.right - self.left


def half_height(axis, signal, *, background) -> Peak:
    """Linear interpolation on one isolated peak above an explicit constant background."""
    x, y = array64(axis), array64(signal)
    base = real64(background)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3 or np.any(x[1:] <= x[:-1]):
        raise ValueError("Peak requires three increasing coordinates aligned with signal")
    top = int(np.argmax(y))
    level = .5 * float(y[top]) + .5 * base
    if not base < level < y[top] or np.count_nonzero(y == y[top]) != 1:
        raise ValueError("Expected unique peak above background")
    above = np.flatnonzero(y >= level)
    lo, hi = above[0], above[-1]
    if lo == 0 or hi == len(y)-1:
        raise ValueError("Truncated window, need samples below half maximum on both sides")
    if (np.any(np.diff(y[lo:top+1]) < 0) or np.any(np.diff(y[top:hi+1]) > 0)
            or y[lo] == y[lo+1] == level or y[hi] == y[hi-1] == level):
        raise ValueError("Multiple peaks or ambiguous half maximum, select a single peak or model")

    def crossing(i, j):
        fraction = (level - y[i]) / (y[j] - y[i])
        return float(x[i] + fraction * (x[j] - x[i]))

    left, right = crossing(lo-1, lo), crossing(hi+1, hi)
    if not left < x[top] < right:
        raise ValueError("Insufficient coordinate precision for FWHM")
    return Peak(float(x[top]), level, left, right)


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
