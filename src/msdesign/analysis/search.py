"""Numerical proposals only. No model evaluation, mutable solver state or external actions."""

from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, real64, vector


class Proposal(NamedTuple):
    point: tuple[float, ...] | None
    reason: str


def bisect(measured, *, interval, width, residual_tolerance=None):
    """Refine ONE known continuous root bracket, or a monotone boundary if tolerance is None.

    Supply signed residuals at (x,) keys. No interpolation across an invalid measurement.
    Width alone never establishes a root.
    """
    left, right = vector(interval, 2)
    width = real64(width)
    tol = None if residual_tolerance is None else real64(residual_tolerance)
    if left >= right or width <= 0 or tol is not None and tol < 0:
        raise ValueError("Specify increasing interval, positive width and nonnegative residual limit")
    samples = []
    for (x,), y in measured.items():
        x = real64(x)
        if not left <= x <= right:
            raise ValueError("Measurement outside branch interval")
        if y is None:
            return Proposal(None, "incomplete_bracket")
        samples.append((x, real64(y)))
    if tol is not None and any(abs(y) <= tol for _, y in samples):
        return Proposal(None, "residual_met")
    for x in (left, right):
        if (x,) not in measured:
            return Proposal((x,), "endpoint")
    samples.sort()
    changes = [(a, b) for (a, y), (b, z) in zip(samples, samples[1:]) if (y < 0) != (z < 0)]
    if len(changes) != 1:
        return Proposal(None, "multiple_brackets" if changes else "no_bracket")
    a, b = changes[0]
    if b-a <= width:
        return Proposal(None, "boundary_resolved" if tol is None else "residual_unmet")
    x = a/2 + b/2
    return Proposal((x,), "bisect") if a < x < b else Proposal(None, "precision_limit")


def local_search(measured, *, start, bounds, steps, resolution, direction):
    """Bounded coordinate search. Poll both sides in a fixed order, then halve the steps."""
    box = array64(bounds)
    if box.ndim != 2 or box.shape[1] != 2 or not len(box) or np.any(box[:, 0] >= box[:, 1]):
        raise ValueError("Each axis requires increasing limits")
    n = len(box)
    start, steps, tol = (vector(v, n) for v in (start, steps, resolution))

    def inside(p):
        return all(a <= x <= b for x, (a, b) in zip(p, box, strict=True))

    if (not inside(start) or direction not in ("min", "max")
            or any(t <= 0 or t > h for t, h in zip(tol, steps, strict=True))):
        raise ValueError("Check start, direction, positive steps and resolution")
    for point, y in measured.items():
        if not inside(vector(point, n)):
            raise ValueError("Candidate out of bounds")
        if y is None:
            return Proposal(None, "incomplete_measurement")
        real64(y)
    if start not in measured:
        return Proposal(start, "initial")
    center, h = start, np.asarray(steps)
    better = min if direction == "min" else max
    while True:
        best = center
        for i, (a, b) in enumerate(box):
            x = center[i]
            if (x > a and x-tol[i] == x) or (x < b and x+tol[i] == x):
                return Proposal(None, "precision_limit")
            for value in (max(a, x-h[i]), min(b, x+h[i])):
                p = (*center[:i], float(value), *center[i+1:])
                if p not in measured:
                    return Proposal(p, "neighbor")
                best = better(best, p, key=measured.get)
        if best != center:
            center = best
            continue
        if np.all(h <= tol):
            return Proposal(None, "resolution_reached")
        h = np.maximum(h/2, tol)


def bounded_correction(response, residual, *, lower, upper, scales, rank_tolerance):
    """Constrained local least squares in the declared input units, on active axes only."""
    from scipy.optimize import lsq_linear

    a, r = array64(response), array64(residual)
    lo, hi, scales = map(array64, (lower, upper, scales))
    tol = real64(rank_tolerance)
    if (a.ndim != 2 or r.shape != (len(a),) or not a.size or not 0 < tol < 1
            or not lo.shape == hi.shape == scales.shape == (a.shape[1],)
            or np.any(lo >= hi) or np.any(scales <= 0)):
        raise ValueError("Inconsistent response, residual, limits or positive scales")
    singular = np.linalg.svd(a * scales, compute_uv=False)
    if len(singular) < a.shape[1] or singular[-1] <= singular[0] * tol:
        return Proposal(None, "rank_deficient")
    solution = lsq_linear(a, -r, bounds=(lo, hi))
    if not solution.success:
        return Proposal(None, "no_bounded_solution")
    return Proposal(vector(solution.x, a.shape[1]), "correction")
