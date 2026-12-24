"""Neutral constituents in the local rest frame of the experiment, in SI."""

from dataclasses import dataclass, field
from math import expm1, fsum, isclose

from .kinematics import BOLTZMANN_J_K
from .quantities import real64, vector
from .species import Species


@dataclass(frozen=True)
class Gas:
    """One local Maxwellian. Zero temperature explicitly selects a cold target."""

    species: Species
    density_m3: float = field(metadata={"unit": "1/m³", "label": "Number density"})
    temperature_k: float
    velocity_m_s: tuple[float, float, float] = (0., 0., 0.)

    def __post_init__(self):
        if type(self.species) is not Species or self.species.charge_c:
            raise ValueError("Specify neutral background species")
        for key in ("density_m3", "temperature_k"):
            value = real64(getattr(self, key))
            if value < 0:
                raise ValueError("Negative density or absolute temperature")
            object.__setattr__(self, key, value)
        object.__setattr__(self, "velocity_m_s", vector(self.velocity_m_s, 3))

    @property
    def ideal_pressure_pa(self):
        return real64(self.density_m3*BOLTZMANN_J_K*self.temperature_k)

    @classmethod
    def ideal(cls, species, pressure_pa, temperature_k, velocity_m_s=(0., 0., 0.)):
        t = real64(temperature_k)
        if t <= 0:
            raise ValueError("Partial pressure conversion requires positive temperature")
        return cls(species, real64(pressure_pa)/(BOLTZMANN_J_K*t), t, velocity_m_s)


def ideal_mixture(fractions, *, pressure_pa, temperature_k, velocity_m_s=(0., 0., 0.)):
    """Mole fractions at common temperature and bulk velocity, never mass fractions."""
    parts = {s: real64(x) for s, x in fractions.items()}
    if not isclose(fsum(parts.values()), 1., rel_tol=0, abs_tol=1e-14) or min(parts.values()) < 0:
        raise ValueError("Gas mole fractions must be nonnegative and sum to one")
    return tuple(Gas.ideal(s, real64(pressure_pa)*x, temperature_k, velocity_m_s) for s, x in parts.items())


def cold_mean_free_path_m(density_m3, cross_section_m2):
    """No finite mean free path in vacuum or for a suppressed channel."""
    n, area = map(real64, (density_m3, cross_section_m2))
    if min(n, area) < 0:
        raise ValueError("Negative density or cross section")
    return real64(1/(n*area)) if n and area else None


def first_event_probability(density_m3, cross_section_m2, length_m):
    """Straight path, uniform cold stationary targets and constant eligible cross section."""
    n, sigma, length = map(real64, (density_m3, cross_section_m2, length_m))
    if min(n, sigma, length) < 0:
        raise ValueError("Density, cross section and path length must be nonnegative")
    return -expm1(-n*sigma*length)
