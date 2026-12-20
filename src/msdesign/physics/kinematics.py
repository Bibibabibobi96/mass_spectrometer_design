"""Nonrelativistic SI transforms. The calling model chooses the distribution."""

from math import sqrt

import numpy as np

from .quantities import array64, real64
from .species import Species

BOLTZMANN_J_K = 1.380649e-23


def speed_m_s(species: Species, energy_j):
    energy = array64(energy_j)
    if np.any(energy < 0):
        raise ValueError("Negative kinetic energy")
    return np.sqrt(2 * energy / species.mass_kg)


def velocity_m_s(species: Species, energy_j, direction):
    """Combine one speed per row with a shared or row-wise direction."""
    v = speed_m_s(species, energy_j)
    axis = array64(direction)
    if axis.ndim not in (1, 2) or axis.shape[-1] != 3 or v.ndim > 1:
        raise ValueError("Specify 3D direction and scalar or per-row energy")
    if v.ndim and axis.ndim == 2 and len(v) != len(axis):
        raise ValueError("Energy and direction row counts differ")
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    if not np.all((norm > 0) & np.isfinite(norm)):
        raise ValueError("Direction cannot be normalized")
    return v[..., None] * (axis/norm)


def thermal_sigma_m_s(species: Species, temperature_k):
    temperature = real64(temperature_k)
    if temperature < 0:
        raise ValueError("Negative thermodynamic temperature")
    return sqrt(BOLTZMANN_J_K * temperature / species.mass_kg)
