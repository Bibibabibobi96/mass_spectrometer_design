"""Transverse sections. Local u points outwards, v is tangential."""

from dataclasses import dataclass
from functools import cached_property
from math import comb, cos, pi, sin, tan

import numpy as np
from scipy.optimize import brentq

from ...geometry.curves import BSplineCurve, Line, Path
from ...geometry.solids import Cylinder, EllipticCylinder, Extrude
from ...physics.quantities import circle_direction, integer, real64


def _positive(owner, *names):
    for name in names:
        value = real64(getattr(owner, name))
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        object.__setattr__(owner, name, value)


@dataclass(frozen=True)
class Round:
    radius_m: float

    def __post_init__(self):
        _positive(self, "radius_m")


@dataclass(frozen=True)
class Ellipse:
    radial_m: float
    tangential_m: float

    def __post_init__(self):
        _positive(self, "radial_m", "tangential_m")


@dataclass(frozen=True)
class Equipotential:
    """Finite branch of Re[(u+iv)^n]=r0^n, cut at +/- half_angle_rad."""

    order: int
    aperture_m: float
    half_angle_rad: float
    back_m: float
    tolerance_m: float

    def __post_init__(self):
        object.__setattr__(self, "order", integer(self.order))
        _positive(self, "aperture_m", "half_angle_rad", "back_m", "tolerance_m")
        if self.order < 2 or self.half_angle_rad >= pi/(2*self.order):
            raise ValueError("Cut must lie strictly inside the positive branch")
        if self.back_m <= self.front_m(self.half_angle_rad)[0]:
            raise ValueError("Back must be beyond both ends of the cut")

    def front_m(self, angle_rad):
        angle = real64(angle_rad)
        if abs(angle) > self.half_angle_rad:
            raise ValueError("Outside the cut")
        return self.aperture_m * circle_direction(angle) / cos(self.order*angle)**(1/self.order)

    @property
    def tip_curvature_radius_m(self):
        return self.aperture_m/(self.order-1)

    @cached_property
    def contour(self):
        # Cubic Hermite in v. Bound the entire residual polynomial by its Bernstein
        # hull and divide by a lower bound for d Re(w^n)/du on this sector.
        n, cut, r = self.order, self.half_angle_rad, self.aperture_m
        minimum = n*cos((n-1)*cut)
        weights = np.array([comb(3*n, i) for i in range(3*n+1)], float)
        spans = []

        def fit(a, b, depth):
            p, q = (complex(*self.front_m(t))/r for t in (a, b))
            h = (q.imag-p.imag)/3
            controls = np.array([p, p+h*(tan((n-1)*a)+1j), q-h*(tan((n-1)*b)+1j), q])
            coeff = controls * [1, 3, 3, 1]
            power = np.polynomial.polynomial.polypow(coeff, n, maxpower=None)
            residual = np.max(abs(power.real/weights-1))
            rounding = 32*n*np.finfo(float).eps*max(abs(controls))**n
            if (min(controls.real) >= 1-4*np.finfo(float).eps and
                    (residual+rounding)*r <= minimum*self.tolerance_m):
                spans.append(tuple((w.real*r, w.imag*r) for w in controls))
                return
            if depth >= 16 or rounding*r >= minimum*self.tolerance_m:
                raise ValueError("Cannot resolve this cut at the requested profile tolerance")
            mid = (a+b)/2
            fit(a, mid, depth+1)
            fit(mid, b, depth+1)

        fit(-cut, 0., 0)
        fit(0., cut, 0)
        controls = (spans[0][0], *(c for span in spans for c in span[1:]))
        knots = (0., *(i for i in range(len(spans)+1) for _ in range(3)), len(spans))
        front = BSplineCurve(degree=3, knots=knots, control_points_m=controls)
        a, b = controls[0], controls[-1]
        c, d = (self.back_m, b[1]), (self.back_m, a[1])
        return Path((front, Line(b, c), Line(c, d), Line(d, a)))


def equipotential_width(order, aperture_m, half_width_m, *, back_m, tolerance_m):
    """Use the tangential half width instead of a second independent cut angle."""
    n, r, v = integer(order), real64(aperture_m), real64(half_width_m)
    if n < 2 or min(r, v) <= 0:
        raise ValueError("Require order >= 2 and positive aperture and width")
    angle = brentq(lambda a: sin(a)/cos(n*a)**(1/n)-v/r, 0., np.nextafter(pi/(2*n), 0.),
                   xtol=1e-16)
    return Equipotential(n, r, angle, back_m, tolerance_m)


Profile = Round | Ellipse | Equipotential | Path


def extruded(profile, aperture_m, length_m):
    """Return solid and radial origin. Custom contours use the beam axis as origin."""
    if type(profile) is Round:
        return Cylinder(profile.radius_m, length_m), aperture_m+profile.radius_m
    if type(profile) is Ellipse:
        return EllipticCylinder(profile.radial_m, profile.tangential_m, length_m), aperture_m+profile.radial_m
    if type(profile) is Equipotential:
        if profile.aperture_m != aperture_m:
            raise ValueError("Use the profile's own aperture")
        profile = profile.contour
    return Extrude(profile, length_m), 0.
