"""Weighted populations, repeated events and distributions. No instrument or file conventions."""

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
        raise ValueError("权重须为一维非负数组")
    try:
        return Tally(len(w), fsum(w))
    except OverflowError as error:
        raise ValueError("总权重超出 float64 范围") from error


class EventTotals(NamedTuple):
    population: Tally
    parents: Tally
    events: Tally

    @property
    def parent_fraction(self):
        return self.parents.weight_ratio_to(self.population)

    @property
    def event_yield(self):
        return self.events.weight_ratio_to(self.population)


def event_totals(source, *, parent_rows):
    """Use birth rows already resolved by the observation or by source.rows_for."""
    from ..particles.release import ids

    rows = ids(parent_rows)
    if np.any((rows < 0) | (rows >= len(source.weight))):
        raise ValueError("事件的母群行号越界")
    unique = np.unique(rows)
    parents = tally(source.weight[unique])
    events = parents if len(unique) == len(rows) else tally(source.weight[rows])
    return EventTotals(tally(source.weight), parents, events)


class Moments(NamedTuple):
    sample: Tally
    effective_count: float
    mean: np.ndarray
    covariance: np.ndarray

    @property
    def sigma(self):
        return np.sqrt(self.covariance.diagonal())


def moments(values, *, weights):
    """Population moments. Rows are samples, columns are observables, even for one column."""
    x, w = array64(values), array64(weights)
    sample = tally(w)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[1] or len(x) != sample.count or not sample.weight:
        raise ValueError("分布须逐行对应权重，且总权重须为正")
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
        return Moments(sample, 1. / float(p @ p), immutable(offset + center), immutable(covariance))


def weighted_quantiles(values, *, weights, probabilities):
    """Left inverse of the empirical CDF, including for equal weights."""
    x, w, q = array64(values), array64(weights), array64(probabilities)
    sample = tally(w)
    if x.shape != w.shape or not sample.weight:
        raise ValueError("分位数须逐行对应权重，且总权重须为正")
    if q.ndim != 1 or np.any((q < 0) | (q > 1)):
        raise ValueError("分位概率须为 [0, 1] 内的一维数组")
    order = np.argsort(x, kind="stable")
    order = order[w[order] > 0]
    cumulative = np.cumsum(w[order])
    index = np.searchsorted(cumulative, q * cumulative[-1])
    index[q == 1] = len(order)-1
    return x[order[index]]
