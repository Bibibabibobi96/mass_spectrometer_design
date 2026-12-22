"""Nonrelativistic SI transforms. The calling model chooses the distribution."""

from math import hypot, sqrt, tau
from typing import NamedTuple

import numpy as np

from .quantities import array64, real64, vector
from .species import Species

BOLTZMANN_J_K = 1.380649e-23


class ElectrostaticScale(NamedTuple):
    length: float
    voltage: float
    electric: float
    speed: float
    duration: float
    action: float


def electrostatic_scale(length, voltage):
    """Ratios for a geometrically similar static problem at fixed mass and charge."""
    s, v = real64(length), real64(voltage)
    if min(s, v) <= 0:
        raise ValueError("Require positive length and potential-difference ratios")
    return ElectrostaticScale(s, v, v/s, sqrt(v), s/sqrt(v), s*sqrt(v))


def kinetic_energy_j(species: Species, velocity_m_s):
    """A signed scalar component, one 3-vector or rows of 3-vectors."""
    v = array64(velocity_m_s)
    if not v.ndim:
        return .5 * species.mass_kg * float(v)**2
    if v.shape[-1] != 3:
        raise ValueError("Specify a scalar or 3D velocities")
    return .5 * species.mass_kg * np.sum(v*v, axis=-1)


def momentum_kg_m_s(species: Species, velocity_m_s):
    v = array64(velocity_m_s)
    if v.shape[-1:] != (3,):
        raise ValueError("Specify 3D velocities")
    return species.mass_kg * v


def lorentz_per_charge(electric_v_m, velocity_m_s, magnetic_t):
    """SI kernel for already aligned vectors. Pass zero for an absent electric interaction."""
    return electric_v_m if magnetic_t is None else electric_v_m + np.cross(velocity_m_s, magnetic_t)


def electrostatic_work_j(species: Species, initial_v, final_v):
    """Work of a static potential difference, including the sign of the charge."""
    return species.charge_c * (array64(initial_v) - array64(final_v))


def barrier_factors(energy_v, barrier_v):
    """Changes of sqrt(E) and its reciprocal for a single visit to a potential plateau.

    Use K_normal / abs(q) and sign(q) * delta_phi. The transmitted branch only.
    """
    energy, barrier = real64(energy_v), array64(barrier_v)
    if energy <= 0 or np.any(barrier >= energy):
        raise ValueError("Require positive incident and transmitted normal energy")
    free, shifted = sqrt(energy), np.sqrt(energy - barrier)
    change = -barrier / (free + shifted)
    return change, -change / (free * shifted)


def cyclotron_angular_frequency_rad_s(species: Species, magnetic_t):
    """Signed coefficient of v cross the magnetic unit vector."""
    return species.charge_to_mass_c_kg * hypot(*vector(magnetic_t, 3))


def magnetic_rigidity_tm(species: Species, transverse_energy_j):
    """Magnitude of transverse momentum per absolute charge (T m)."""
    if not species.charge_c:
        raise ValueError("Magnetic rigidity requires a charged particle")
    return species.mass_kg*speed_m_s(species, transverse_energy_j)/abs(species.charge_c)


def gyroradius_m(species: Species, velocity_m_s, magnetic_t):
    """Velocity in the guiding-centre frame for a magnetic orbit."""
    b = vector(magnetic_t, 3)
    omega = cyclotron_angular_frequency_rad_s(species, b)
    if not omega:
        raise ValueError("No cyclotron motion")
    return hypot(*np.cross(vector(velocity_m_s, 3), np.asarray(b)/hypot(*b))) / abs(omega)


def speed_m_s(species: Species, energy_j):
    energy = array64(energy_j)
    if np.any(energy < 0):
        raise ValueError("Negative kinetic energy")
    return np.sqrt(2 * energy / species.mass_kg)


def circular_speed_m_s(species: Species, radius_m, radial_electric_v_m):
    """Transverse circular orbit with electric field positive outwards."""
    radius = real64(radius_m)
    inward = -species.charge_to_mass_c_kg * real64(radial_electric_v_m)
    if radius <= 0 or inward <= 0:
        raise ValueError("Circular motion requires positive radius and inward acceleration")
    return sqrt(radius * inward)


def rf_pseudopotential_j(species: Species, peak_electric_v_m, frequency_hz):
    """Cycle-averaged energy for a single sinusoid with a common spatial phase."""
    frequency = real64(frequency_hz)
    if frequency <= 0:
        raise ValueError("Positive carrier frequency required")
    amplitude = hypot(*vector(peak_electric_v_m, 3))
    return (species.charge_c * amplitude / (tau*frequency))**2 / (4*species.mass_kg)


def micromotion(species, *, cosine_v_m, sine_v_m, frequency_hz, phase_rad):
    """Leading displacement, velocity and mean kinetic energy for one coherent frequency."""
    f, p = real64(frequency_hz), real64(phase_rad)
    if f <= 0:
        raise ValueError("Positive carrier frequency required")
    c, s = (np.array(vector(v, 3)) for v in (cosine_v_m, sine_v_m))
    k = species.charge_to_mass_c_kg/(tau*f)
    dx = -k*(c*np.cos(p)+s*np.sin(p))/(tau*f)
    dv = k*(c*np.sin(p)-s*np.cos(p))
    return dx, dv, rf_pseudopotential_j(species, c, f)+rf_pseudopotential_j(species, s, f)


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
