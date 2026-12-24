"""Descriptive error budgets and inference under explicit sampling assumptions."""

from math import log, sqrt
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, boolean, immutable, integer, integers64, real64
from .statistics import centered_moments, moments, tally


class ErrorBudget(NamedTuple):
    variances: np.ndarray
    covariance_terms: np.ndarray
    sigma: float


def error_budget(values, *, weights, coefficients):
    """Rows are matched observations. The upper triangle holds 2*c_i*c_j*cov_ij."""
    x, c = array64(values), array64(coefficients)
    if x.ndim != 2 or c.shape != (x.shape[1],):
        raise ValueError("Specify linear coefficient per observable")
    stats, deviations = centered_moments(x, weights)
    covariance = stats.covariance * np.outer(c, c)
    # Sum on each matched row before taking the norm, even when segments cancel.
    sigma = real64(np.linalg.norm(deviations @ c))
    return ErrorBudget(immutable(covariance.diagonal()), immutable(np.triu(2*covariance, 1)), sigma)


def _tail(confidence):
    level = real64(confidence)
    if not 0 < level < 1:
        raise ValueError("Confidence level must be between zero and one")
    return .5*(1-level)


def wilson_interval(*, successes, independent_trials, confidence):
    """Wilson score interval for independent, equally weighted Bernoulli trials."""
    k, n = integer(successes), integer(independent_trials)
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("Expected successes between zero and positive independent trial count")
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


def repeatability(independent_values, *, independent_ids, reference=None, reference_ids=None,
                  used_for_selection=()):
    """One value per independent group. Paired mode uses current minus matched reference."""
    x = array64(independent_values)
    keys = integers64(independent_ids)
    unique = set(keys)
    if x.shape != keys.shape or len(x) < 2 or len(unique) != len(keys):
        raise ValueError("Expected at least two independent repeats")
    if not unique.isdisjoint(integers64(used_for_selection)):
        raise ValueError("Independent validation cannot reuse selection samples")
    if (reference is None) != (reference_ids is None):
        raise ValueError("Pairing requires both control values and group IDs")
    if reference is not None:
        y, other = array64(reference), integers64(reference_ids)
        if y.shape != x.shape or other.shape != keys.shape or unique != set(other):
            raise ValueError("Independent groups must correspond one to one")
        x = x[np.argsort(keys)] - y[np.argsort(other)]
    n = len(x)
    stats = moments(x, weights=np.ones(n))
    sd = float(stats.sigma[0])*sqrt(n/(n-1))
    return Repeatability(n, float(stats.mean[0]), sd, sd/sqrt(n))


class ScenarioSummary(NamedTuple):
    minimum: float
    maximum: float
    mean: float
    sigma: float
    pass_fraction: float | None


def scenarios(values, *, weights, passed=None):
    """Descriptive range over ALL cases. Fractions use the explicitly supplied distribution."""
    x, w = array64(values), array64(weights)
    if x.ndim != 1:
        raise ValueError("Expected one metric per case")
    stats = moments(x, weights=w)
    fraction = None
    if passed is not None:
        flags = np.asarray(tuple(map(boolean, passed)))
        if flags.shape != x.shape:
            raise ValueError("Specify pass status per case")
        fraction = tally(w[flags]).weight_ratio_to(stats.sample)
    return ScenarioSummary(float(x.min()), float(x.max()), float(stats.mean[0]),
                           float(stats.sigma[0]), fraction)


def cluster_mean_interval(values, *, weights, independent_ids, confidence, resamples, seed):
    """Percentile bootstrap of the weighted mean. Resample whole families or pulses."""
    x, w, units = array64(values), array64(weights), integers64(independent_ids)
    count, seed, tail = integer(resamples), integer(seed), _tail(confidence)
    if x.shape != w.shape or x.shape != units.shape or count < 2 or seed < 0:
        raise ValueError("Specify group IDs, values, weights, resample count and nonnegative seed")
    sample = tally(w)
    keys, group = np.unique(units, return_inverse=True)
    if len(keys) < 2 or not sample.weight:
        raise ValueError("Expected two independent groups and positive weights")
    group = group.reshape(-1)
    mass = np.bincount(group, weights=w)
    if np.any(mass == 0):
        raise ValueError("Zero-weight group may give zero resampling denominator")
    offset = x[np.argmax(w)]
    sums = np.bincount(group, weights=(x-offset)*(w/sample.weight))
    mass /= sample.weight
    rng = np.random.default_rng(seed)
    estimates = np.empty(count)
    for i in range(count):
        selection = rng.integers(len(keys), size=len(keys))
        estimates[i] = sums[selection].sum()/mass[selection].sum()
    return tuple(offset+np.quantile(estimates, [tail, 1-tail]))


def equivalent(difference_interval, *, allowed):
    """Compare a bounded difference or a paired interval with prespecified margins."""
    lo, hi = map(real64, difference_interval)
    low, high = map(real64, allowed)
    if not low <= 0 <= high or lo > hi:
        raise ValueError("Specify ordered differences and equivalence limits around zero")
    if low <= lo and hi <= high:
        return True
    if hi < low or lo > high:
        return False
    return None


def resolved_sign(value, *, error):
    """None when the stated absolute error includes zero, except an exact zero."""
    x, e = real64(value), real64(error)
    if e < 0:
        raise ValueError("Expected a nonnegative bound")
    return int(np.sign(x)) if not e or abs(x) > e else None


class Refinement(NamedTuple):
    changes: np.ndarray
    observed_order: float | None


def refinement(step_sizes, values, *, resolution=0.):
    """Estimate change along one step axis for already comparable scalar values."""
    h, x = array64(step_sizes), array64(values)
    floor = real64(resolution)
    if floor < 0:
        raise ValueError("Observation resolution must be nonnegative")
    if h.ndim != 1 or h.shape != x.shape or len(h) < 2 or np.any(h <= 0) or np.any(np.diff(h) >= 0):
        raise ValueError("Provide two decreasing positive steps and corresponding results")
    changes = np.diff(x)
    order = None
    if len(h) >= 3:
        a, b = changes[-2:]
        ratio = h[-2]/h[-1]
        floor = max(floor, 8*np.spacing(np.max(np.abs(x[-3:]))))
        if (np.isfinite(ratio) and ratio > 1 and np.isclose(h[-3]/h[-2], ratio, rtol=1e-12, atol=0)
                and np.sign(a) == np.sign(b) and abs(a) > abs(b) > floor):
            order = (log(abs(a))-log(abs(b)))/log(ratio)
    return Refinement(immutable(changes), order)
