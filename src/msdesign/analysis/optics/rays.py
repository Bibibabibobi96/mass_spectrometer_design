"""Uncoupled first-order rays in (offset in m, mechanical slope along forward s)."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ...physics.quantities import array64, circle_direction, real64
from ..statistics import moments
from .phase_space import linear_trend


def double_aperture(first_m, second_m, *, separation_m, shape):
    """Field-free measure in position and slope. Slit half-widths or disk radii."""
    a, b, length = map(real64, (first_m, second_m, separation_m))
    if min(a, b, length) <= 0 or shape not in ("slit", "disk"):
        raise ValueError("Specify positive opening sizes, separation and slit or disk")
    # (x, slope) -> (x, x + length*slope) has Jacobian length per plane.
    return real64(4*a*b/length if shape == "slit" else (np.pi*a*b/length)**2)


class Image(NamedTuple):
    distance_m: float | None
    magnification: float | None


class CardinalPoints(NamedTuple):
    front_focal_length_m: float
    back_focal_length_m: float
    front_principal_m: float
    back_principal_m: float


@dataclass(frozen=True)
class RayMap:
    """Between specified normal sections, at fixed reference energy and on one forward branch."""
    a: float
    b_m: float
    c_per_m: float
    d: float

    def __post_init__(self):
        for name in ("a", "b_m", "c_per_m", "d"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.determinant <= 0:
            raise ValueError("Singular, reversed or unresolved ray map")

    @property
    def determinant(self):
        return real64(self.a*self.d - self.b_m*self.c_per_m)

    @property
    def matrix(self):
        return np.array([[self.a, self.b_m], [self.c_per_m, self.d]])

    def then(self, downstream):
        """Consecutive ideal maps in the same section basis and momentum convention."""
        return RayMap(*(downstream.matrix @ self.matrix).flat)

    def apply(self, rays):
        x = array64(rays)
        if x.shape[-1:] != (2,):
            raise ValueError("Expected (offset, slope) per ray")
        return x @ self.matrix.T

    @property
    def cardinal(self):
        """Principal plane offsets from entrance and exit, positive downstream."""
        c = self.c_per_m
        if not c:
            return None
        return CardinalPoints(-self.determinant/c, -1/c, (self.d-self.determinant)/c, (1-self.a)/c)

    def image(self, *, object_distance_m):
        """Positive object distance upstream. None denotes parallel rays or infinity."""
        if object_distance_m is None:
            return Image(-self.a/self.c_per_m if self.c_per_m else None, None)
        s = real64(object_distance_m)
        divisor = self.c_per_m*s + self.d
        if not divisor:
            return Image(None, None)
        return Image(-(self.a*s+self.b_m)/divisor, self.determinant/divisor)


def drift(length_m):
    length = real64(length_m)
    if length < 0:
        raise ValueError("Forward drift requires nonnegative length")
    return RayMap(1., length, 0., 1.)


def thin_lens(power_per_m):
    return RayMap(1., 0., -real64(power_per_m), 1.)


class SectorOptics(NamedTuple):
    radial: RayMap
    vertical: RayMap
    dispersion_m: float
    dispersion_slope: float
    variable: str


def sector_optics(*, radius_m, angle_rad, radial_index, vertical_index, variable):
    """Solve x'' + n*x/R^2 = delta/R and y'' + m*y/R^2 = 0 between radial faces."""
    r, angle, n, m = map(real64, (radius_m, angle_rad, radial_index, vertical_index))
    if r <= 0 or angle <= 0 or min(n, m) < 0 or variable not in ("total_energy_over_kinetic", "momentum_fraction"):
        raise ValueError("Specify radius, arc angle, nonnegative focusing indices and dispersion convention")

    def plane(index):
        phase = np.sqrt(index)*angle
        c, sine = circle_direction(phase)
        b = r*angle*(sine/phase if phase else 1.)
        return RayMap(c, b, -index*b/r**2, c)

    radial = plane(n)
    dispersion = .5*r*(angle*np.sinc(np.sqrt(n)*angle/(2*np.pi)))**2
    return SectorOptics(radial, plane(m), dispersion, radial.b_m/r, variable)


class LinearLimits(NamedTuple):
    waist_m: float | None
    minimum_width_m: float
    collimating_power_per_m: float | None
    minimum_slope_sigma: float


def linear_limits(position_m, slope, *, weights):
    """Fixed membership. None means every distance or every power gives the same spread."""
    x, u = map(array64, (position_m, slope))
    if x.ndim != 1 or x.shape != u.shape:
        raise ValueError("Align positions and mechanical slopes")
    sx, su = moments(np.column_stack((x, u)), weights=weights).sigma
    distance = power = None
    width, spread = sx, su
    if su:
        k, width = linear_trend(u, x, weights=weights)
        distance = -k
    if sx:
        power, spread = linear_trend(x, u, weights=weights)
    return LinearLimits(distance, width, power, spread)
