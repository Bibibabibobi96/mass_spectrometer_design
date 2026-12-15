"""Axial mirror energy and ideal piecewise-linear electrostatic reflection."""
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np


@dataclass(frozen=True)
class Reflection:
    turn_m: float
    round_trip_s: float
    return_velocity_m_s: float
    entrance_axial_energy_j: float


def axial_energy_j(species, velocity_m_s: float) -> float:
    return 0.5 * species.mass_kg * velocity_m_s ** 2


def reflect(species, axial_velocity_m_s: float, distance_m, potential_v) -> Reflection:
    """Propagate along increasing inward distance, then back to the entrance.

    Potential is interpolated linearly in each interval. A positive residual
    barrier is required except at the exact edge of a segment; a flat segment
    at zero speed is not an isolated turn.
    """
    distance = np.asarray(distance_m, dtype=float)
    potential = np.asarray(potential_v, dtype=float)
    if (distance.shape != potential.shape or distance.ndim != 1 or len(distance) < 2
            or distance[0] != 0 or np.any(np.diff(distance) <= 0)
            or not np.isfinite(distance).all() or not np.isfinite(potential).all()
            or not isfinite(axial_velocity_m_s) or axial_velocity_m_s <= 0):
        raise ValueError("invalid axial mirror profile or incoming velocity")
    energy = axial_energy_j(species, axial_velocity_m_s)
    remaining = energy - species.charge_c * (potential - potential[0])
    time_s = 0.
    for index, length in enumerate(np.diff(distance)):
        vin = sqrt(2 * remaining[index] / species.mass_kg)
        if remaining[index + 1] <= 0:
            travelled = length * remaining[index] / (remaining[index] - remaining[index + 1])
            return Reflection(float(distance[index] + travelled),
                              2 * (time_s + 2 * travelled / vin), -axial_velocity_m_s, energy)
        vout = sqrt(2 * remaining[index + 1] / species.mass_kg)
        time_s += 2 * length / (vin + vout)
    raise ValueError("the supplied axial profile does not turn the particle")


def period_slopes_per_v(period_s, energies_v, *, step_v: float):
    """Normalized period slopes at declared energy nodes, using the same profile."""
    if not isfinite(step_v) or step_v <= 0:
        raise ValueError("mirror difference step must be positive")
    return tuple((period_s(energy + step_v) - period_s(energy - step_v))
                 / (2 * step_v * period_s(energy)) for energy in energies_v)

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

    z, ez = (np.asarray(column, dtype=float) for column in (z_m, ez_v_m))
    if (z.ndim != 1 or len(z) < 3 or ez.shape != z.shape or np.count_nonzero(z == 0) != 1
            or not z[0] < 0 < z[-1] or not np.isfinite(z).all() or not np.isfinite(ez).all()
            or np.any(np.diff(z) <= 0) or not isfinite(axial_energy_v) or axial_energy_v <= 0
            or type(quadrature_order) is not int or quadrature_order < 2):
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
