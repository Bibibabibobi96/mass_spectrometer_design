"""Round-lens reductions and voltage searches with explicit physical branches."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ...analysis.statistics import moments
from ...fields.cylindrical import SteppedTube
from ...physics.quantities import array64, real64, vector
from .paraxial import TurningPoint, paraxial


def ideal_tube(lens, *, edges_m, group_v):
    """Replace each finite gap by a specified wall step and extend both ends to infinity."""
    rings = lens.positioned
    edges = vector(edges_m, len(rings)-1)
    if set(group_v) != {r.group for r in rings}:
        raise ValueError("Supply the local groups exactly once")
    bore = rings[0].sections_m[0][1]
    if any(a != bore for r in rings for _, a, _ in r.sections_m):
        raise ValueError("Stepped wall requires equal, constant inner radii")
    for left, edge, right in zip(rings[:-1], edges, rings[1:], strict=True):
        if not left.sections_m[-1][0] <= edge <= right.sections_m[0][0]:
            raise ValueError("Specify a step in each physical gap")
    return SteppedTube(bore, edges, tuple(group_v[r.group] for r in rings))


class VoltageFit(NamedTuple):
    interval_v: tuple[float, float]
    status: str
    voltage_v: float | None
    residual: float | None


def image_voltages(base, response, species, *, entrance_energy_j, object_distance_m, image_distance_m,
                   brackets_v, tolerance_v, residual_tolerance):
    """One continuous bracket per candidate. Solve a ray height, never divide by a focal pole."""
    d, tol, limit = map(real64, (image_distance_m, tolerance_v, residual_tolerance))
    if tol <= 0 or limit < 0:
        raise ValueError("Specify voltage and image-residual tolerances")
    initial = (1., 0.) if object_distance_m is None else (real64(object_distance_m), 1.)

    @lru_cache(maxsize=32)
    def height(v):
        ray = paraxial(base.shifted(response, v), species, entrance_energy_j=entrance_energy_j)
        x, u = ray.apply(initial)
        return real64(x+d*u)

    fits = []
    for bracket in brackets_v:
        a, b = vector(bracket, 2)
        if not a < b:
            raise ValueError("Specify increasing voltage bounds")
        try:
            left, right = height(a), height(b)
        except TurningPoint:
            # At any fixed z the interpolated energy is affine in the control.
            # Only two strictly passing endpoints establish the whole bracket.
            fits.append(VoltageFit((a, b), "turning", None, None))
            continue
        if left == right == 0:
            fits.append(VoltageFit((a, b), "nonunique", None, None))
        elif left and right and np.signbit(left) == np.signbit(right):
            fits.append(VoltageFit((a, b), "unbracketed", None, None))
        else:
            root, info = brentq(height, a, b, xtol=tol, full_output=True, disp=False)
            residual = height(root)
            status = "resolved" if info.converged and abs(residual) <= limit else "unresolved"
            fits.append(VoltageFit((a, b), status, root, residual))
    return tuple(fits)


def collimate(base, response, species, rays, *, weights, entrance_energy_j, interval_v, tolerance_v):
    """Minimize actual projected slope spread on one declared unimodal forward interval."""
    x = array64(rays)
    a, b = vector(interval_v, 2)
    tol = real64(tolerance_v)
    if not a < b or tol <= 0 or x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("Specify a bounded branch and aligned rays")
    def sigma(v):
        matrix = paraxial(base.shifted(response, v), species, entrance_energy_j=entrance_energy_j)
        return moments(matrix.apply(x)[:, 1], weights=weights).sigma[0]

    ends = [(sigma(a), a), (sigma(b), b)]
    result = minimize_scalar(sigma, bounds=(a, b), method="bounded", options={"xatol": tol})
    if not result.success:
        raise ArithmeticError(result.message)
    spread, v = min(*ends, (result.fun, result.x))
    if ends[0][0] == ends[1][0] == spread:
        return VoltageFit((a, b), "nonunique", None, spread)
    return VoltageFit((a, b), "interior" if a < v < b else "bound", v, spread)
