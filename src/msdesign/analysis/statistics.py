"""Weighted numerical summaries for aligned values, independent of particle and event records."""

from itertools import accumulate
from math import fsum
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable


class Tally(NamedTuple):
    count: int
    weight: float

    def weight_ratio_to(self, denominator):
        return self.weight / denominator.weight if denominator.weight else None

    def count_ratio_to(self, denominator):
        return self.count / denominator.count if denominator.count else None


def tally(weights):
    w = array64(weights)
    if w.ndim != 1 or np.any(w < 0):
        raise ValueError("Expected 1D nonnegative weights")
    try:
        return Tally(len(w), fsum(w))
    except OverflowError as error:
        raise ValueError("Total weight exceeds float64 range") from error


def weight_units(weights):
    """Exact running sums for nonempty validated weights. Binary denominators are powers of two."""
    scale = max(w.as_integer_ratio()[1] for w in weights)
    ratios = (w.as_integer_ratio() for w in weights)
    return scale, (n*(scale//d) for n, d in ratios)


def bin_indices(x, edges):
    """Array inputs. Left closed except for the inclusive final right endpoint."""
    if edges.ndim != 1 or len(edges) < 2 or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("Specify strictly increasing bin edges")
    if x.min() < edges[0] or x.max() > edges[-1]:
        raise ValueError("Bins do not cover all samples")
    return np.searchsorted(edges[1:-1], x, side="right")


class Moments(NamedTuple):
    sample: Tally
    effective_count: float
    mean: np.ndarray
    covariance: np.ndarray

    @property
    def sigma(self):
        return np.sqrt(self.covariance.diagonal())

    @property
    def rms(self):
        """About the supplied origin, including the displacement of the mean."""
        return np.hypot(self.mean, self.sigma)


def moments(values, *, weights):
    """Population moments. Rows are samples, columns are observables, even for one column."""
    return centered_moments(values, weights)[0]


def centered_moments(values, weights):
    """Retain the weighted deviations for rank/area before rounding the absolute mean."""
    x, w = array64(values), array64(weights)
    sample = tally(w)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[1] or len(x) != sample.count or not sample.weight:
        raise ValueError("Distribution requires aligned weights with positive total")
    # Center before averaging to retain small spreads on a large clock offset.
    positive = w > 0
    if not positive.all():
        x, w = x[positive], w[positive]
    p = w / sample.weight
    with np.errstate(over="raise", invalid="raise"):
        offset = x[np.argmax(p)]
        delta = x - offset
        center = p @ delta
        delta -= center
        delta *= np.sqrt(p)[:, None]
        covariance = delta.T @ delta
        return Moments(sample, 1. / float(p @ p), immutable(offset + center), immutable(covariance)), delta


def weighted_quantiles(values, *, weights, probabilities):
    """Left inverse of the empirical CDF, including for equal weights."""
    x, w, q = array64(values), array64(weights), array64(probabilities)
    sample = tally(w)
    if x.shape != w.shape or not sample.weight:
        raise ValueError("Quantiles require aligned weights with positive total")
    if q.ndim != 1 or np.any((q < 0) | (q > 1)):
        raise ValueError("Expected 1D probabilities in [0, 1]")
    if not q.size:
        return np.empty(0)
    order = np.argsort(x, kind="stable")
    order = order[w[order] > 0]
    positive = w[order]
    if np.all(positive == positive[0]):
        cumulative = np.arange(1, len(order)+1)/len(order)
    else:
        scale, units = weight_units(positive)
        cumulative = np.fromiter((s/scale/sample.weight for s in accumulate(units)), float, count=len(order))
    index = np.searchsorted(cumulative, q)
    index[q == 1] = len(order)-1
    return x[order[index]]
