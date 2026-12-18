"""Neutral constituents in the local rest frame of the experiment, in SI."""

from dataclasses import dataclass
from math import expm1, fsum, isclose

from .kinematics import BOLTZMANN_J_K
from .quantities import real64, vector
from .species import Species


@dataclass(frozen=True)
class Gas:
    """One local Maxwellian. Zero temperature explicitly selects a cold target."""

    species: Species
    density_m3: float
    temperature_k: float
    velocity_m_s: tuple[float, float, float] = (0., 0., 0.)

    def __post_init__(self):
        if type(self.species) is not Species or self.species.charge_c:
            raise ValueError("背景气体须为明确的中性物种")
        for key in ("density_m3", "temperature_k"):
            value = real64(getattr(self, key))
            if value < 0:
                raise ValueError("数密度和绝对温度不能为负")
            object.__setattr__(self, key, value)
        object.__setattr__(self, "velocity_m_s", vector(self.velocity_m_s, 3))

    @property
    def ideal_pressure_pa(self):
        return real64(self.density_m3*BOLTZMANN_J_K*self.temperature_k)

    @classmethod
    def ideal(cls, species, pressure_pa, temperature_k, velocity_m_s=(0., 0., 0.)):
        t = real64(temperature_k)
        if t <= 0:
            raise ValueError("由绝对分压求数密度需要正温度")
        return cls(species, real64(pressure_pa)/(BOLTZMANN_J_K*t), t, velocity_m_s)


def ideal_mixture(fractions, *, pressure_pa, temperature_k, velocity_m_s=(0., 0., 0.)):
    """Mole fractions at common temperature and bulk velocity, never mass fractions."""
    parts = {s: real64(x) for s, x in fractions.items()}
    if not isclose(fsum(parts.values()), 1., rel_tol=0, abs_tol=1e-14) or min(parts.values()) < 0:
        raise ValueError("气体摩尔分数须非负且总和为 1")
    return tuple(Gas.ideal(s, real64(pressure_pa)*x, temperature_k, velocity_m_s) for s, x in parts.items())


def first_event_probability(density_m3, cross_section_m2, length_m):
    """Straight path, uniform cold stationary targets and constant eligible cross section."""
    n, sigma, length = map(real64, (density_m3, cross_section_m2, length_m))
    if min(n, sigma, length) < 0:
        raise ValueError("数密度、截面和路程须非负")
    return -expm1(-n*sigma*length)
