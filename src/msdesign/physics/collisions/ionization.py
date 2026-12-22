"""Target-rest partial data for prescribed electron impact models. See theory.md."""
import numpy as np

from ..species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C, Species, electron
from .rates import Channel, CrossSection


def _channel(target, threshold_ev, energy_ev, areas, reference, share):
    e = ELEMENTARY_CHARGE_C
    xs = CrossSection(tuple(e*energy_ev), tuple(1e-20*areas), "target", "ionization",
                      reference, electron(), target)
    return Channel(reference, electron(), target, "ionization", xs, threshold_ev*e, primary_fraction=share)


def nitrogen_parent_ion(*, primary_fraction):
    """N2+ only. State-unresolved parent yield, excluding dissociative products."""
    energy = np.array([15.581, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5, 21, 21.5, 22,
                       22.5, 23, 23.5, 24, 24.5, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80,
                       85, 90, 95, 100, 110, 120, 140, 160, 180, 200])
    sigma = np.array([0, .0211, .0466, .0713, .0985, .129, .164, .199, .230, .270, .308, .344,
                      .380, .418, .455, .492, .528, .565, .603, .640, .929, 1.16, 1.37, 1.52,
                      1.60, 1.66, 1.72, 1.74, 1.78, 1.80, 1.81, 1.82, 1.83, 1.85, 1.85, 1.83,
                      1.81, 1.78, 1.72, 1.67, 1.61])
    return _channel(Species("N2", 28.0134*ATOMIC_MASS_KG, 0), energy[0], energy, sigma,
                    "10.1063/5.0150618/table10/N2+/threshold-linear-v1", primary_fraction)


def argon_effective_ionization(*, primary_fraction):
    """eduPIC effective ionization channel on an explicit 0.1 eV grid, not resolved charge states."""
    energy = np.arange(158, 2001)/10.
    excess = energy - 15.8
    sigma = 970*excess/(70+energy)**2 + .06*excess**2*np.exp(-energy/9)
    return _channel(Species("Ar", 39.948*ATOMIC_MASS_KG, 0), 15.8, energy, sigma,
                    "10.1088/1361-6595/ac0b55/Ar-effective-0.1eV-v1", primary_fraction)
