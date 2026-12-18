"""Descriptive error budgets and inference under explicit sampling assumptions."""

from math import log, sqrt
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

from ..particles.release import ids
from ..physics.quantities import array64, immutable, integer, real64
from .population import _centered_moments, moments, tally


class ErrorBudget(NamedTuple):
    variances: np.ndarray
    covariance_terms: np.ndarray
    sigma: float


def error_budget(values, *, weights, coefficients):
    """Rows are matched observations. The upper triangle holds 2*c_i*c_j*cov_ij."""
    x, c = array64(values), array64(coefficients)
    if x.ndim != 2 or c.shape != (x.shape[1],):
        raise ValueError("每列观测量须给出对应的线性系数")
    stats, deviations = _centered_moments(x, weights)
    covariance = stats.covariance * np.outer(c, c)
    # Sum on each matched row before taking the norm, even when segments cancel.
    sigma = real64(np.linalg.norm(deviations @ c))
    return ErrorBudget(immutable(covariance.diagonal()), immutable(np.triu(2*covariance, 1)), sigma)


def _tail(confidence):
    level = real64(confidence)
    if not 0 < level < 1:
        raise ValueError("置信水平须在 0 与 1 之间")
    return .5*(1-level)


def wilson_interval(*, successes, independent_trials, confidence):
    """Wilson score interval for independent, equally weighted Bernoulli trials."""
    k, n = integer(successes), integer(independent_trials)
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("须满足 0 ≤ 成功次数 ≤ 独立试验数，且试验数为正")
    z = -NormalDist().inv_cdf(_tail(confidence))
    center = k + z*z/2
    radius = z*sqrt(k*(1-k/n) + z*z/4)
    return (0. if k == 0 else (center-radius)/(n+z*z),
            1. if k == n else (center+radius)/(n+z*z))


class Repeatability(NamedTuple):
    count: int
    mean: float
    sample_sigma: float
    standard_error: float


def repeatability(independent_values):
    """One equally weighted value per independent experiment, possibly a paired difference."""
    x = array64(independent_values)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("至少需要两个独立重复的结果")
    n = len(x)
    stats = moments(x, weights=np.ones(n))
    sd = float(stats.sigma[0])*sqrt(n/(n-1))
    return Repeatability(n, float(stats.mean[0]), sd, sd/sqrt(n))


def cluster_mean_interval(values, *, weights, independent_ids, confidence, resamples, seed):
    """Percentile bootstrap of the weighted mean. Resample whole families or pulses."""
    x, w, units = array64(values), array64(weights), ids(independent_ids)
    count, seed, tail = integer(resamples), integer(seed), _tail(confidence)
    if x.shape != w.shape or x.shape != units.shape or count < 2 or seed < 0:
        raise ValueError("须逐行提供独立组编号、数值和权重，指定重抽次数和非负种子")
    sample = tally(w)
    keys, group = np.unique(units, return_inverse=True)
    if len(keys) < 2 or not sample.weight:
        raise ValueError("至少需要两个独立组和正权重")
    group = group.reshape(-1)
    mass = np.bincount(group, weights=w)
    if np.any(mass == 0):
        raise ValueError("全零权重组可能导致重抽分母为零")
    offset = x[np.argmax(w)]
    sums = np.bincount(group, weights=(x-offset)*(w/sample.weight))
    mass /= sample.weight
    rng = np.random.default_rng(seed)
    estimates = np.empty(count)
    for i in range(count):
        selection = rng.integers(len(keys), size=len(keys))
        estimates[i] = sums[selection].sum()/mass[selection].sum()
    return tuple(offset+np.quantile(estimates, [tail, 1-tail]))


class Refinement(NamedTuple):
    changes: np.ndarray
    observed_order: float | None


def refinement(step_sizes, values):
    """One positive, decreasing numerical step. A trend alone never certifies convergence."""
    h, x = array64(step_sizes), array64(values)
    if h.ndim != 1 or h.shape != x.shape or len(h) < 2 or np.any(h <= 0) or np.any(np.diff(h) >= 0):
        raise ValueError("至少给两档严格递减的正步长及对应结果")
    changes = np.diff(x)
    order = None
    if len(h) >= 3:
        a, b = changes[-2:]
        ratio = h[-2]/h[-1]
        if (np.isclose(h[-3]/h[-2], ratio, rtol=1e-12, atol=0)
                and np.sign(a) == np.sign(b) and abs(a) > abs(b) > 0):
            order = log(abs(a/b))/log(ratio)
    return Refinement(immutable(changes), order)
