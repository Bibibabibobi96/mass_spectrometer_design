"""Local axial kinematics. Row k is the coefficient of the kth power, not a derivative."""

import numpy as np

from .quantities import array64, integer, real64


def speed_scale(species):
    """Speed at one volt of axial kinetic energy per absolute charge."""
    if not species.charge_c:
        raise ValueError("Energy per charge requires a charged particle")
    return np.sqrt(2 * abs(species.charge_to_mass_c_kg))


def positive_root(squared):
    """Positive speeds (or reduced speeds) on one transmitted branch."""
    x = array64(squared)
    if x.ndim not in (1, 2) or not len(x) or np.any(x[0] <= 0):
        raise ValueError("Require strictly positive energy on every crossing")
    v = np.empty_like(x)
    v[0] = np.sqrt(x[0])
    for n in range(1, len(x)):
        v[n] = (x[n] - np.sum(v[1:n] * v[n-1:0:-1], axis=0)) / (2*v[0])
    return v


def inverse_speed(speed):
    """Series of seconds per metre for positive oriented flight speeds."""
    v = array64(speed)
    if v.ndim not in (1, 2) or not len(v) or np.any(v[0] <= 0):
        raise ValueError("Require forward flight")
    b = np.empty_like(v)
    b[0] = 1/v[0]
    for n in range(1, len(v)):
        b[n] = -np.sum(v[1:n+1] * b[n-1::-1], axis=0) / v[0]
    return b


def energy_slowness(species, energy_v, *, order):
    """Drift seconds per metre expanded in axial energy change per absolute charge (V)."""
    n = integer(order)
    if n < 0:
        raise ValueError("Negative expansion order")
    energy = np.zeros(n+1)
    energy[0] = real64(energy_v)
    if n:
        energy[1] = 1.
    return inverse_speed(positive_root(energy))/speed_scale(species)
