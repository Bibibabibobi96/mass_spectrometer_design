"""Single local two-body and three-body events. All thresholds are centre-of-mass energies."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np

from ..kinematics import velocity_m_s
from ..quantities import vector
from ..species import Species, electron
from .rates import oriented


@dataclass(frozen=True)
class Scattering:
    primary_m_s: tuple | None
    neutral_m_s: tuple | None
    products: tuple[tuple[Species, tuple], ...] = ()


def ion_pair(ion, momentum, kinetic_j, direction):
    """Split the remaining momentum and kinetic energy between the ion and emitted electron."""
    me, mi = electron().mass_kg, ion.mass_kg
    drift = np.asarray(momentum)/(me+mi)
    remaining = np.asarray(kinetic_j) - .5*(me+mi)*np.sum(drift**2, axis=-1)
    if np.any(remaining < 0):
        raise ValueError("Ionization loss insufficient for threshold and recoil")
    ve = velocity_m_s(electron(), remaining*(mi/(me+mi)), direction)
    return drift-(me/mi)*ve, drift+ve


def scatter(channel, incident_m_s, target_m_s, rng):
    """Known incident velocities, one eligible event. Identity changes follow the chosen process."""
    v, u = (np.asarray(vector(a, 3)) for a in (incident_m_s, target_m_s))
    relative = v-u
    g = float(np.linalg.norm(relative))
    if not g or not channel.area(g):
        raise ValueError("Zero relative speed or effective cross section")
    if channel.process == "exchange":
        # Equal-mass resonant transfer. The fast neutral leaves the charged population.
        return Scattering(None, tuple(v), ((channel.projectile, tuple(u)),))
    m, M = channel.projectile.mass_kg, channel.target.mass_kg
    cm = (m*v+M*u)/(m+M)
    energy = .5*channel.reduced_mass_kg*g*g
    available = energy-channel.threshold_j
    q = rng.random()
    c = 2*q-1 if channel.cosine is None else channel.cosine(energy, q)
    direction = oriented(relative, c, 2*pi*rng.random())
    speed = sqrt(2*available/channel.reduced_mass_kg)
    if channel.process != "ionization":
        a = speed*direction/(m+M)
        return Scattering(tuple(cm+M*a), tuple(cm-m*a))

    # First split: primary versus recoiling pair. Second split: relative motion within that pair.
    fraction = channel.primary_fraction
    primary = speed*sqrt(fraction)*M/(m+M)*direction
    positive = Species(channel.target.kind+"+", M-m, -channel.projectile.charge_c)
    recoil = -m/M*primary
    d = oriented(relative, 2*rng.random()-1, 2*pi*rng.random())
    vi, ve = ion_pair(positive, np.zeros(3), available*(1-fraction), d)
    return Scattering(tuple(cm+primary), None, ((positive, tuple(cm+recoil+vi)),
                                                (electron(), tuple(cm+recoil+ve))))
