"""Instrument comparisons under declared coverage and independent measurements."""

from typing import NamedTuple

import numpy as np

from ...physics.quantities import array64, boolean, immutable, integer, real64, vector


def common_ranges(*ranges):
    """Intersection of supported closed intervals. Tested points are zero-width intervals."""
    def merged(group):
        result = []
        for a, b in sorted(vector(pair, 2) for pair in group):
            if a > b:
                raise ValueError("Reversed limits")
            if result and result[-1][1] >= a:
                a, previous = result.pop()
                b = max(b, previous)
            result.append((a, b))
        return result

    first, *rest = ranges
    left = merged(first)
    for group in rest:
        right = merged(group)
        result = []
        i = j = 0
        while i < len(left) and j < len(right):
            a, b = left[i]
            c, d = right[j]
            if max(a, c) <= min(b, d):
                result.append((max(a, c), min(b, d)))
            if b <= d:
                i += 1
            else:
                j += 1
        left = result
    return tuple(left)


class Rates(NamedTuple):
    elapsed_s: float
    pushes_hz: float
    acquisitions_hz: float
    updates_hz: float
    independent_hz: float | None
    qualified_hz: float | None
    yield_per_s: float


def rates(*, elapsed_s, pushes, acquisitions, updates, qualified_by_group, yield_total):
    """Use elapsed wall time. Supply one assessment per independent group, including failures."""
    t, total = real64(elapsed_s), real64(yield_total)
    p, a, u = map(integer, (pushes, acquisitions, updates))
    rows = () if qualified_by_group is None else tuple(qualified_by_group)
    n = len(rows)
    if (t <= 0 or min(p, a, u) < 0 or n > u or total < 0
            or len({k for k, _ in rows}) != n):
        raise ValueError("Check counts, duplicate groups, duration and yield")
    rate = None if qualified_by_group is None else n/t
    passed = None if rate is None else sum(boolean(q) for _, q in rows)/t
    return Rates(t, p/t, a/t, u/t, rate, passed, total/t)


class LevelCheck(NamedTuple):
    levels: np.ndarray
    false_positive_fraction: float
    relative_bias: np.ndarray
    cv: np.ndarray
    detection_fraction: np.ndarray
    detected_rows: np.ndarray
    qualified_rows: np.ndarray


def check_levels(levels, readings, *, independent_ids, used_ids, slope, offset,
                 threshold, max_false_positive, min_detection, max_relative_bias, max_cv):
    """Validation of a fixed positive calibration. One row per level and column per repeat.

    Start with a held-out blank row at zero. Report the blank separately and
    index the remaining positive levels only. Do not interpolate across failures.
    """
    x, y = array64(levels), array64(readings)
    ids = tuple(independent_ids)
    m, b, cut = map(real64, (slope, offset, threshold))
    p, f = real64(min_detection), real64(max_false_positive)
    bias_limit, cv_limit = real64(max_relative_bias), real64(max_cv)
    if (x.ndim != 1 or x.size < 2 or x[0] != 0 or np.any(np.diff(x) <= 0)
            or y.shape != (len(x), len(ids)) or len(ids) < 2 or len(set(ids)) != len(ids)
            or not set(ids).isdisjoint(used_ids) or m <= 0 or not 0 <= f < p <= 1
            or min(bias_limit, cv_limit) < 0):
        raise ValueError("Check standards, independent replicates and acceptance limits")
    blank = float((y[0] > cut).mean())
    x, y = x[1:], y[1:]
    estimated = (y-b)/m
    mean = estimated.mean(axis=1)
    bias = mean/x-1
    cv = np.divide(estimated.std(axis=1, ddof=1), mean, where=mean > 0,
                   out=np.full_like(mean, np.inf))
    detected = (y > cut).mean(axis=1)
    found = (blank <= f) & (detected >= p)
    passed = found & (abs(bias) <= bias_limit) & (cv <= cv_limit)
    return LevelCheck(immutable(x), blank, immutable(bias), immutable(cv), immutable(detected),
                      immutable(np.flatnonzero(found)), immutable(np.flatnonzero(passed)))


def dynamic_range(lower, upper):
    """Ratio of independently substantiated limits for the same working interval."""
    lo, hi = real64(lower), real64(upper)
    if not 0 < lo <= hi:
        raise ValueError("Require positive ordered quantification limits")
    return real64(hi/lo)
