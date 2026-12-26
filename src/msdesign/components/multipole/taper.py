"""Straight tilted axes, circular normal sections and common oblique end cuts."""

from dataclasses import dataclass
from functools import cached_property
from math import atan, cos, hypot, pi, sin, sqrt
from typing import NamedTuple

from scipy.optimize import brentq

from ...geometry.electrodes import Body
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Cylinder, Frustum, Moved
from ...physics.quantities import paired_direction, real64, real_fields
from .design import _sine


class Section(NamedTuple):
    aperture_m: float
    axis_radius_m: float
    normal_radius_m: float
    radial_m: float
    tangential_m: float

    def gap_m(self, order):
        s = _sine(order)
        return 2*((self.aperture_m+self.radial_m)*s -
                  hypot(self.radial_m*s, self.tangential_m*sqrt(1-s*s)))


def tilted_rod_limit_m(order, *, aperture_m, tilt_rad, gap_m):
    """Constant rod radius at a specified transverse clearance and station."""
    r, angle, gap = map(real64, (aperture_m, tilt_rad, gap_m))
    s = _sine(order)
    if gap < 0 or r*s <= gap/2 or abs(angle) >= pi/2:
        raise ValueError("No feasible aperture, angle or gap")
    c = 1/cos(angle)
    return (r*s-gap/2)*(hypot(c*s, sqrt(1-s*s))+c*s)/(1-s*s)


@dataclass(frozen=True)
class Taper:
    exit_aperture_m: float
    exit_rod_radius_m: float | None = None

    def __post_init__(self):
        real_fields(self, "exit_aperture_m")
        if self.exit_rod_radius_m is not None:
            real_fields(self, "exit_rod_radius_m")

    def resolve(self, guide):
        a = guide.profile.radius_m
        b = a if self.exit_rod_radius_m is None else self.exit_rod_radius_m
        line = TiltedRods(guide.start_m, guide.stop_m, guide.aperture_m, self.exit_aperture_m, a, b)
        if min(line.exit_m, b) <= 0 or line.min_gap_m(guide.order) <= 0:
            raise ValueError("Invalid exit dimensions or intersecting rods")
        return line


@dataclass(frozen=True)
class TiltedRods:
    start_m: float
    stop_m: float
    entrance_m: float
    exit_m: float
    a_m: float
    b_m: float

    @cached_property
    def tilt_rad(self):
        length = self.stop_m-self.start_m
        beta = atan((self.exit_m-self.entrance_m)/length)
        d = (self.b_m-self.a_m)/length
        if d == 0:
            return beta
        angle = brentq(lambda x: x-atan(d*cos(x))-beta, -pi/2, pi/2, xtol=1e-16)
        if abs(2*angle-beta) >= pi/2:
            raise ValueError("Outer generator does not span the specified length")
        return angle

    @property
    def rod_length_m(self):
        return (self.stop_m-self.start_m)/cos(self.tilt_rad)

    @property
    def slope(self):
        return (self.b_m-self.a_m)/self.rod_length_m

    def section(self, z_m):
        f = (real64(z_m)-self.start_m)/(self.stop_m-self.start_m)
        if not 0 <= f <= 1:
            raise ValueError("Outside rod interval")
        a = (1-f)*self.a_m+f*self.b_m
        r = (1-f)*self.entrance_m+f*self.exit_m
        c, h = cos(self.tilt_rad), sin(self.tilt_rad)*self.slope
        inner, outer = a/(c+h), a/(c-h)
        return Section(r, r+inner, a, (inner+outer)/2, c*sqrt(inner*outer))

    def min_gap_m(self, order):
        return min(self.section(z).gap_m(order) for z in (self.start_m, self.stop_m))

    def body(self, guide, segment, i):
        a, b = map(self.section, (segment.start_m, segment.stop_m))
        c, s = cos(self.tilt_rad), sin(self.tilt_rad)
        x, y = paired_direction(guide.order, i, guide.angle_rad)
        length = segment.stop_m-segment.start_m
        # Extend the generators beyond both cutting planes, never the metal.
        pad = 2*abs(s)*max(a.radial_m, b.radial_m)
        lo, hi = a.normal_radius_m-pad*self.slope, b.normal_radius_m+pad*self.slope
        span = length/c+2*pad
        rod = Cylinder(lo, span) if lo == hi else Frustum(lo, hi, span)
        if pad:
            axis = Placement(((c, 0, s), (0, 1, 0), (-s, 0, c)),
                             (a.axis_radius_m-pad*s, 0., -pad*c))
            width = 4*max(a.aperture_m+2*a.radial_m, b.aperture_m+2*b.radial_m)
            rod = Boolean("intersection", Moved(rod, axis), (Box(width, width, length),))
        pose = Placement(((x, -y, 0), (y, x, 0), (0, 0, 1)), (0., 0., segment.start_m))
        if not pad:
            pose = pose.compose(Placement(translation_m=(a.axis_radius_m, 0., 0.)))
        return Body(segment.label(f"rod_{i}"), rod, pose)
