"""Partial reaction cross sections and collision rates in a prescribed neutral bath."""

from collections.abc import Callable
from dataclasses import dataclass
from math import erf, exp, expm1, pi, sqrt

import numpy as np

from ..gas import Gas
from ..kinematics import thermal_sigma_m_s
from ..quantities import real64, vector
from ..species import Species, electron


PROCESSES = ("elastic", "excitation", "exchange", "ionization")


@dataclass(frozen=True)
class CrossSection:
    """Linear partial cross section on a closed energy interval. No extrapolation."""

    energy_j: tuple[float, ...]
    area_m2: tuple[float, ...]
    frame: str
    process: str
    reference: str

    def __post_init__(self):
        if (self.process not in PROCESSES or type(self.reference) is not str or not self.reference.strip()):
            raise ValueError("须指定分项反应和确定版本的截面来源")
        e, s = tuple(map(real64, self.energy_j)), tuple(map(real64, self.area_m2))
        if (len(e) < 2 or len(e) != len(s) or min(e) < 0 or min(s) < 0 or min(np.diff(e)) <= 0
                or self.frame not in ("cm", "target")):
            raise ValueError("截面须给出能量参照系、非负递增能量和对应的非负分项截面")
        object.__setattr__(self, "energy_j", e)
        object.__setattr__(self, "area_m2", s)

    def __call__(self, energy_j):
        e = real64(energy_j)
        if not self.energy_j[0] <= e <= self.energy_j[-1]:
            raise ValueError("碰撞能量超出截面数据，禁止外推")
        return float(np.interp(e, self.energy_j, self.area_m2))


@dataclass(frozen=True)
class Channel:
    """A distinct partial process. The model name identifies its data and assumptions."""

    model: str
    projectile: Species
    target: Species
    process: str
    area_m2: float | CrossSection | Callable[[float], float]
    threshold_j: float = 0.
    cosine: Callable[[float, float], float] | None = None
    primary_fraction: float | None = None

    def __post_init__(self):
        if (not isinstance(self.model, str) or not self.model.strip() or type(self.projectile) is not Species
                or type(self.target) is not Species or self.target.charge_c
                or self.process not in PROCESSES):
            raise ValueError("须指定作用依据、入射物种、中性靶和支持的反应")
        if isinstance(self.area_m2, CrossSection) and self.area_m2.process != self.process:
            raise ValueError("分项截面与反应不符")
        if not callable(self.area_m2):
            area = real64(self.area_m2)
            if area < 0:
                raise ValueError("碰撞截面须非负")
            object.__setattr__(self, "area_m2", area)
        threshold = real64(self.threshold_j)
        if threshold < 0 or (threshold > 0) != (self.process in ("excitation", "ionization")):
            raise ValueError("激发与电离须指定正的质心阈值，其余过程阈值为零")
        object.__setattr__(self, "threshold_j", threshold)
        if self.cosine is not None and not callable(self.cosine):
            raise ValueError("散射角须给出质心系余弦分位函数")
        if self.process == "exchange" and (not self.projectile.charge_c or self.cosine is not None
                                           or self.projectile.mass_kg != self.target.mass_kg):
            raise ValueError("仅支持等质量共振电荷交换，速度由靶给出")
        if self.process == "ionization":
            fraction = real64(self.primary_fraction)
            if self.projectile != electron() or self.target.mass_kg <= electron().mass_kg or not 0 <= fraction <= 1:
                raise ValueError("单电离须指定电子、合适的靶和主电子相对运动能量份额")
            object.__setattr__(self, "primary_fraction", fraction)
        elif self.primary_fraction is not None:
            raise ValueError("只有电离使用主电子能量份额")

    @property
    def reduced_mass_kg(self):
        m, M = self.projectile.mass_kg, self.target.mass_kg
        return m*M/(m+M)

    @property
    def lookup_mass_kg(self):
        return (self.projectile.mass_kg if isinstance(self.area_m2, CrossSection)
                and self.area_m2.frame == "target" else self.reduced_mass_kg)

    def area(self, speed):
        g = real64(speed)
        if g < 0:
            raise ValueError("相对速率不能为负")
        if .5*self.reduced_mass_kg*g*g < self.threshold_j:
            return 0.
        if not callable(self.area_m2):
            return self.area_m2
        value = real64(self.area_m2(.5*self.lookup_mass_kg*g*g))
        if value < 0:
            raise ValueError("截面不能为负")
        return value


def _relative(channel, gas, velocity_m_s):
    if type(gas) is not Gas or gas.species != channel.target:
        raise ValueError("实际气体与碰撞对象不符")
    drift = np.subtract(vector(velocity_m_s, 3), gas.velocity_m_s)
    return drift, float(np.linalg.norm(drift)), thermal_sigma_m_s(gas.species, gas.temperature_k)


def _mean_speed(w, s):
    if w < 1e-5*s:
        return sqrt(8/pi)*s*(1+(w/s)**2/6)
    return sqrt(2/pi)*s*exp(-.5*(w/s)**2) + (w+s*s/w)*erf(w/(sqrt(2)*s))


def _weighted_speed(channel, w, s, quantile=None):
    """Integrate g sigma(g) over the drifting Maxwell speed law. z=(g-w)/s."""
    from scipy.integrate import quad
    from scipy.optimize import brentq

    a = w/s
    lo = max(-12., (sqrt(2*channel.threshold_j/channel.reduced_mass_kg)-w)/s)
    hi = 12.
    if lo >= hi:
        if quantile is not None:
            raise ValueError("阈值超出热碰撞求积范围")
        return 0.
    knots = []
    if isinstance(channel.area_m2, CrossSection):
        knots = [(sqrt(2*e/channel.lookup_mass_kg)-w)/s for e in channel.area_m2.energy_j]
        if knots[0] > lo or knots[-1] < hi:
            raise ValueError("热气体求积区间超出截面数据，禁止外推")

    def integrand(z):
        u = a + z
        factor = -expm1(-2*a*u)/a if a else 2*u
        return u*factor*exp(-.5*z*z)/sqrt(2*pi) * (s*u)*channel.area(s*u)

    def integral(stop):
        value, error = quad(integrand, lo, stop, points=[x for x in knots if lo < x < stop],
                            epsabs=0., epsrel=1e-9, limit=100+len(knots))
        if error > 1e-7*value:
            raise ArithmeticError("热碰撞率求积未收敛")
        return value

    total = integral(hi)
    if quantile is None:
        return total
    if not total:
        raise ValueError("当前条件不能发生该碰撞")
    z = brentq(lambda x: integral(x)-quantile*total, lo, hi)
    return s*(a+z)


def collision_rate(channel, gas, velocity_m_s):
    """Events per second for one incident species and one gas constituent."""
    _, w, s = _relative(channel, gas, velocity_m_s)
    if not gas.density_m3:
        return 0.
    if not s:
        mean = w*channel.area(w)
    elif not callable(channel.area_m2) and not channel.threshold_j:
        mean = channel.area_m2*_mean_speed(w, s)
    else:
        mean = _weighted_speed(channel, w, s)
    return real64(gas.density_m3*mean)


def oriented(axis, cosine, azimuth):
    """Unit vector in the frame about the incident relative velocity."""
    c = real64(cosine)
    if abs(c) > 1:
        raise ValueError("散射角余弦超界")
    n = axis / np.linalg.norm(axis)
    u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    u /= np.linalg.norm(u)
    return c*n + sqrt(1-c*c)*(np.cos(azimuth)*u + np.sin(azimuth)*np.cross(n, u))


def collision_partner(channel, gas, velocity_m_s, rng):
    """Draw the conditional target velocity, proportional to f(target) g sigma(g)."""
    drift, w, s = _relative(channel, gas, velocity_m_s)
    if not gas.density_m3:
        raise ValueError("真空中无碰撞对象")
    if not s:
        if not w*channel.area(w):
            raise ValueError("冷靶碰撞率为零")
        return np.asarray(gas.velocity_m_s)
    if not callable(channel.area_m2) and not channel.threshold_j:
        if not channel.area_m2:
            raise ValueError("截面为零")
        # Envelope (w+|u|)f(u) is a mixture of Maxwell and speed-weighted Maxwell.
        while True:
            u = rng.normal(size=3)
            norm = np.linalg.norm(u)
            if rng.random()*(w+sqrt(8/pi)*s) >= w:
                u *= sqrt(rng.chisquare(4))/norm
            u *= s
            if rng.random()*(w+np.linalg.norm(u)) < np.linalg.norm(drift-u):
                return gas.velocity_m_s+u
    g = _weighted_speed(channel, w, s, rng.random())
    k, u = w*g/(s*s), rng.random()
    c = 1+np.log1p(u*expm1(-2*k))/k if k else 1-2*u
    axis = drift if w else np.array([0., 0., 1.])
    return velocity_m_s-g*oriented(axis, c, 2*pi*rng.random())
