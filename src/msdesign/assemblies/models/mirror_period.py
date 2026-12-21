"""Fast period between two distinct turning points on the same axis."""
from dataclasses import dataclass
from math import sqrt

import numpy as np

from ...physics.quantities import array64, integer, real64


@dataclass(frozen=True)
class SampledMirrorPeriod:
    reduced_period_m_v: float
    turns_m: tuple[float, float]


def sampled_period(z_m, ez_v_m, axial_energy_v: float, *, quadrature_order=16):
    """Integrate both mirror legs using a linearly interpolated sampled Ez.

    The return unit is m/sqrt(V). Both legs include one-way distance; the
    round-trip convention matches W=T0*vz/2. For a negative ion, supply the
    sign-reversed electric field so increasing opposing potential stays positive.
    """
    from scipy.optimize import brentq
    from scipy.special import roots_legendre

    z, ez = array64(z_m), array64(ez_v_m)
    axial_energy_v, quadrature_order = real64(axial_energy_v), integer(quadrature_order)
    if (z.ndim != 1 or len(z) < 3 or ez.shape != z.shape or np.count_nonzero(z == 0) != 1
            or not z[0] < 0 < z[-1] or np.any(np.diff(z) <= 0)
            or axial_energy_v <= 0 or quadrature_order < 2):
        raise ValueError("invalid sampled mirror axis")
    mid = int(np.flatnonzero(z == 0)[0])
    nodes, weights = roots_legendre(quadrature_order)
    unit = (nodes + 1) / 2

    def leg(s, field):
        steps = np.diff(s)
        a = -np.diff(field) / (2 * steps)
        b = -field[:-1]
        node_potential = np.r_[0., np.cumsum((a * steps + b) * steps)]
        # A quadratic can exceed E inside a cell even when both nodes are below.
        slope_zero = np.divide(-b, 2 * a, out=np.zeros_like(b), where=a < 0)
        deepest = np.where((a < 0) & (slope_zero > 0) & (slope_zero < steps), slope_zero, steps)
        picks = np.flatnonzero(node_potential[:-1] + deepest * (b + a * deepest) >= axial_energy_v)
        if not len(picks):
            raise ValueError("sampled axis has no turning point on one mirror leg")
        idx = picks[0]
        capacity = axial_energy_v - node_potential[idx]
        turn = brentq(lambda x: x * (b[idx] + a[idx] * x) - capacity, 0, deepest[idx], xtol=1e-15)
        local_slope = b[idx] + 2 * a[idx] * turn
        if local_slope <= 0:
            raise ValueError("sampled mirror must have an isolated turning point")
        x = steps[:idx, None] * unit
        prior_kinetic = axial_energy_v - node_potential[:idx, None] - x * (b[:idx, None] + a[:idx, None] * x)
        if np.any(prior_kinetic <= 0):
            raise ValueError("sampled trajectory left its physical mirror branch")
        prior_integral = 0.5 * (steps[:idx] @ ((1 / np.sqrt(prior_kinetic)) @ weights))
        # Near turn write kinetic using the derivative at the turning point,
        # and integrate with x=turn*(1-u*u). This avoids potential subtraction.
        turn_integral = sqrt(turn) * (weights @ (1 / np.sqrt(local_slope - a[idx] * turn * unit ** 2)))
        return float(prior_integral + turn_integral), float(s[idx] + turn)

    negative = leg(-z[mid::-1], -ez[mid::-1])
    positive = leg(z[mid:], ez[mid:])
    return SampledMirrorPeriod(negative[0] + positive[0], (-negative[1], positive[1]))
