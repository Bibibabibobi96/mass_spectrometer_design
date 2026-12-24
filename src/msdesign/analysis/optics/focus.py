"""Local and population timing objectives, and fixed-voltage length constraints."""

from typing import NamedTuple

import numpy as np

from ...physics.quantities import array64, integer, real64
from ..search import constrained_fit
from ..statistics import centered_moments, moments, tally


class FocusDistance(NamedTuple):
    status: str
    distance_m: float | None


def zero_slope(time_slope, inverse_speed_slope):
    """Solve t' + D b' = 0 without imposing a physical drift."""
    t, b = real64(time_slope), real64(inverse_speed_slope)
    if not b:
        return FocusDistance("any" if not t else "none", None)
    return FocusDistance("unique", real64(-t/b))


def rms_distance(time_s, seconds_per_m, *, weights):
    """Signed minimum-spread displacement for a fixed membership and affine flight times."""
    t, b = map(array64, (time_s, seconds_per_m))
    if t.ndim != 1 or t.shape != b.shape:
        raise ValueError("Align arrival times and their distance responses")
    cov = moments(np.column_stack((t, b)), weights=weights).covariance
    return zero_slope(cov[0, 1], cov[1, 1])


def sample_focus(position_m, time_s, outward_speed_m_s, *, weights):
    """Return zero position slope and least RMS distances on the same weighted rows."""
    z, t, v = map(array64, (position_m, time_s, outward_speed_m_s))
    if z.ndim != 1 or len(z) < 2 or t.shape != z.shape or v.shape != z.shape or np.any(v <= 0):
        raise ValueError("Require aligned times, positions and forward speeds")
    cov = moments(np.column_stack((z, t, 1/v)), weights=weights).covariance
    if not cov[0, 0]:
        raise ValueError("Position slope requires a spread in the sample")
    return zero_slope(cov[0, 1], cov[0, 2]), zero_slope(cov[1, 2], cov[2, 2])


def require_balance(terms):
    """Reject unresolved cancellation after back-substitution, independently for each row."""
    values = array64(terms)
    if np.any(abs(values.sum(axis=-1)) > np.sqrt(np.finfo(float).eps)*abs(values).sum(axis=-1)):
        raise ArithmeticError("Voltage precision cannot resolve the requested constraints")


class LengthSolution(NamedTuple):
    status: str
    lengths_m: tuple[float, ...] | None
    free_dimensions: int
    relative_residual: float
    condition: float


def focus_lengths(seconds_per_m, lengths_m, *, fixed_time_s):
    """Cancel orders 1..n. None marks a free positive length. Never return an arbitrary member."""
    terms, fixed = array64(seconds_per_m), array64(fixed_time_s)
    lengths = tuple(lengths_m)
    if (terms.ndim != 2 or terms.shape != (fixed.size, len(lengths)) or fixed.ndim != 1
            or len(fixed) < 2 or None not in lengths):
        raise ValueError("Specify matching time columns and at least one unknown length and order")
    free = np.array([v is None for v in lengths])
    d = np.array([0. if v is None else real64(v) for v in lengths])
    if np.any(d[~free] <= 0):
        raise ValueError("Fixed lengths must be positive")
    a = terms[1:, free]
    rhs = -(fixed[1:] + terms[1:] @ d)
    # Normalize each equation independently of its order and units.
    scale = np.max(abs(a), axis=1)
    scale[scale == 0] = 1.
    a, rhs = a / scale[:, None], rhs / scale
    x, _, rank, singular = np.linalg.lstsq(a, rhs, rcond=None)
    freedom = len(x) - int(rank)
    condition = float("inf") if freedom else float(singular[0] / singular[-1])
    residual = abs(a @ x - rhs)
    magnitude = abs(a) @ abs(x) + abs(rhs)
    err = float(np.max(np.divide(residual, magnitude, out=residual, where=magnitude > 0)))
    if err > 64*np.finfo(float).eps*max(a.shape):
        status = "inconsistent" if rank < len(rhs) and not freedom else "unresolved"
    elif freedom:
        status = "underdetermined"
    elif condition * np.finfo(float).eps > np.sqrt(np.finfo(float).eps):
        status = "unresolved"
    else:
        d[free] = x
        status = "unique" if min(x) > 0 else "nonpositive"
        return LengthSolution(status, tuple(map(float, d)), 0, err, condition)
    return LengthSolution(status, None, freedom, err, condition)


def fit_spread(values, response, *, weights, lower, upper, scales, rank_tolerance, preserve=None,
               mode_ids=None):
    """Fit the population standard deviation. Center shifts and responses on identical rows."""
    y, a = map(array64, (values, response))
    if a.ndim != 2 or y.shape != (len(a),):
        raise ValueError("Expected one value and one response row per member")
    values = np.column_stack((y, a))
    if mode_ids is None:
        _, centered = centered_moments(values, weights)
    else:
        # Only independent acquisition modes have separate time centers.
        w = array64(weights)
        mode = np.fromiter(map(integer, mode_ids), dtype=np.int64)
        if mode.shape != y.shape or w.shape != y.shape or not len(mode):
            raise ValueError("Require one mode and weight per observation")
        _, counts = np.unique(mode, return_counts=True)
        groups = np.split(mode.argsort(), counts.cumsum()[:-1])
        blocks = [centered_moments(values[i], w[i]) for i in groups]
        total = tally(w).weight
        centered = np.vstack([rows*np.sqrt(stats.sample.weight/total) for stats, rows in blocks])
    return constrained_fit(centered[:, 1:], centered[:, 0], lower=lower, upper=upper,
                           scales=scales, rank_tolerance=rank_tolerance, preserve=preserve)
