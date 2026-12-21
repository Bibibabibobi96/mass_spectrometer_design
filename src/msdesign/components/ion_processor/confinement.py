"""Axial DC wells. No equilibrium or three-dimensional stability inferred from a cut."""

from math import sqrt
from typing import NamedTuple

import numpy as np

from ...physics.kinematics import thermal_sigma_m_s
from ...physics.quantities import array64, real64


class AxialWell(NamedTuple):
    position_m: float
    stiffness_n_m: float
    angular_frequency_rad_s: float
    left_barrier_j: float
    right_barrier_j: float
    thermal_sigma_m: float


def axial_wells(species, position_m, potential_v, *, temperature_k):
    """Interior minima by local quadratic interpolation, barriers to sampled ends."""
    x, v = map(array64, (position_m, potential_v))
    if (x.ndim != 1 or len(x) < 3 or v.shape != x.shape or np.any(np.diff(x) <= 0)
            or not species.charge_c):
        raise ValueError("Provide charge and an increasing axial cut with at least three potentials")
    sigma = thermal_sigma_m_s(species, temperature_k)
    u = species.charge_c*(v-v[0])
    left, right = np.maximum.accumulate(u), np.maximum.accumulate(u[::-1])[::-1]
    result = []
    for i in np.flatnonzero((u[1:-1] < u[:-2]) & (u[1:-1] < u[2:]))+1:
        a, b = x[i]-x[i-1], x[i+1]-x[i]
        slope = (u[i]-u[i-1])/a
        k = real64(2*((u[i+1]-u[i])/b-slope)/(a+b))
        omega = sqrt(k/species.mass_kg)
        dx = -slope/k-a/2
        minimum = u[i]-.5*k*dx**2
        result.append(AxialWell(float(x[i]+dx), k, omega, float(left[i]-minimum),
                                float(right[i]-minimum), sigma/omega))
    return tuple(result)
