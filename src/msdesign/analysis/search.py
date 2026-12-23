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


class LinearFit(NamedTuple):
    free: int
    rank: int
    singular_values: tuple[float, ...]
    initial_norm: float
    projected_norm: float
    bounded_norm: float
    step: tuple[float, ...]


def constrained_fit(response, residual, *, lower, upper, scales, rank_tolerance, preserve=None):
    """Minimize ||r + A step||. Keep C step = 0 and box limits in the original coordinates.

    Rank refers to observability on the equality tangent, before bounds. A feasible
    minimizer need not be unique. Check the original nonlinear conditions separately.
    """
    from scipy.linalg import null_space
    from scipy.optimize import LinearConstraint, lsq_linear, minimize

    a, r = array64(response), array64(residual)
    lo, hi, scales = map(array64, (lower, upper, scales))
    tol = real64(rank_tolerance)
    if (a.ndim != 2 or r.shape != (len(a),) or not a.size or not 0 < tol < 1
            or not lo.shape == hi.shape == scales.shape == (a.shape[1],)
            or np.any(lo >= hi) or np.any(scales <= 0)):
        raise ValueError("Inconsistent response, residual, limits or positive scales")
    a = a * scales
    lo, hi = lo/scales, hi/scales
    basis = np.eye(len(lo))
    if preserve is not None:
        c = array64(preserve)
        if c.ndim != 2 or c.shape[1] != len(lo) or not len(c) or np.any(lo > 0) or np.any(hi < 0):
            raise ValueError("Require equality rows and a feasible initial point")
        c = c*scales
        magnitude = abs(c).max(axis=1)
        if np.any(magnitude == 0):
            raise ValueError("A zero gradient cannot establish a regular equality")
        basis = null_space(c/magnitude[:, None])

    # Work in units of the objective, even for picosecond or smaller residuals.
    initial = float(np.linalg.norm(r))
    free = basis.shape[1]
    u, singular, vh = np.linalg.svd(a @ basis, full_matrices=False)
    threshold = max(tol * singular.max(initial=0.), np.finfo(float).eps*max(a.shape)*np.linalg.norm(a))
    rank = int(np.sum(singular > threshold))
    projection = u[:, :rank].T @ r
    optimistic = float(np.linalg.norm(r - u[:, :rank] @ projection))
    # Compress the least squares to control dimension. Null directions may still
    # redistribute a correction among supplies at their bounds.
    norm = max(initial, singular.max(initial=0.), np.finfo(float).tiny)
    matrix = (singular[:, None]*vh)/norm
    rhs = -(u.T @ r)/norm
    optimum = -vh[:rank].T @ (projection / singular[:rank])
    step = basis @ optimum
    if rank < free or np.any((step < lo) | (step > hi)):
        if preserve is None:
            solution = lsq_linear(matrix, rhs, bounds=(lo, hi), method="bvls")
        else:
            def objective(x):
                err = matrix @ x - rhs
                return .5*(err @ err), matrix.T @ err

            solution = minimize(objective, np.zeros(free), jac=True, method="SLSQP",
                                constraints=LinearConstraint(basis, lo, hi), options={"ftol": 1e-14})
        if not solution.success:
            raise ArithmeticError("Bounded linear correction did not converge")
        step = basis @ solution.x
    if np.any(step < lo-1e-12) or np.any(step > hi+1e-12):
        raise ArithmeticError("Infeasible control limits")
    step = np.clip(step, lo, hi)
    if preserve is not None and np.any(abs(c @ step) > 1e-12*magnitude*max(1., np.linalg.norm(step))):
        raise ArithmeticError("Could not preserve the specified equalities")
    return LinearFit(free, rank, tuple(singular.tolist()), initial, optimistic,
                     real64(np.linalg.norm(r + a @ step)), vector(step*scales, len(lo)))


def local_correction(response, residual, *, output_scales, lower, upper, scales, rank_tolerance,
                     preserve=None):
    """Compare heterogeneous objectives using explicit physical scales.

    Return an illustrative common step and signed residuals in original units.
    Compare free and resolved dimensions across designs with the same objectives.
    """
    a, r, units = map(array64, (response, residual, output_scales))
    if (a.ndim != 2 or not r.shape == units.shape == (len(a),) or np.any(units <= 0)):
        raise ValueError("One positive physical comparison scale per target")
    fit = constrained_fit(a/units[:, None], r/units, lower=lower, upper=upper, scales=scales,
                          rank_tolerance=rank_tolerance, preserve=preserve)
    return fit, r + a @ fit.step


def bounded_correction(response, residual, *, lower, upper, scales, rank_tolerance):
    """Only propose an update on identifiable independent axes."""
    try:
        fit = constrained_fit(response, residual, lower=lower, upper=upper,
                              scales=scales, rank_tolerance=rank_tolerance)
    except ArithmeticError:
        return Proposal(None, "no_bounded_solution")
    if fit.rank < fit.free:
        return Proposal(None, "rank_deficient")
    return Proposal(fit.step, "correction")
