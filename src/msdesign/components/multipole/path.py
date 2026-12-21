"""Circular sectors and continuous round conductors on transported sections."""

from dataclasses import dataclass
from math import pi, sin

import numpy as np
from scipy.interpolate import make_interp_spline

from ...geometry.centerline import Centerline
from ...geometry.curves import Arc, BSplineCurve, Path
from ...geometry.electrodes import Body
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Moved, Revolve, Sweep
from ...physics.quantities import circle_direction, integer, vector


def _sector(radius, level, a, angle):
    center = (radius, level)
    ring = Revolve(Path((Arc(center, a, 0., pi), Arc(center, a, pi, pi))))
    width = 2*(radius+a)
    clip = Box(2*width, width, 4*a)
    cuts = [Moved(clip, Placement(translation_m=(0., width/2, level-2*a)))]
    if angle < pi:
        c, s = circle_direction(angle)
        cuts.append(Moved(clip, Placement(((-c, s, 0.), (-s, -c, 0.), (0., 0., 1.)),
                                          (s*width/2, -c*width/2, level-2*a))))
    return Boolean("intersection", ring, tuple(cuts))


@dataclass(frozen=True)
class AlongPath:
    """Station offsets are (arclength, change of center radius, roll) in SI."""
    line: Centerline
    initial_x: tuple
    stations: tuple = ()
    spans: int | None = None

    @classmethod
    def circular(cls, radius_m, sweep_rad):
        if not 0 < sweep_rad <= pi:
            raise ValueError("Choose a positive bend through at most a half turn")
        return cls(Centerline(Path((Arc((0., 0.), radius_m, 0., sweep_rad),))), (1., 0., 0.))

    def __post_init__(self):
        object.__setattr__(self, "initial_x", vector(self.initial_x, 3))
        keys = tuple(vector(k, 3) for k in self.stations)
        object.__setattr__(self, "stations", keys)
        if keys and (keys[0] != (0., 0., 0.) or keys[-1][0] != self.line.length_m
                     or any(a[0] >= b[0] for a, b in zip(keys, keys[1:]))):
            raise ValueError("Start at (0,0,0) and cover the full path in order")
        if self.spans is None:
            arc = self.line.path.segments[0]
            if (keys or len(self.line.path.segments) != 1 or type(arc) is not Arc
                    or arc.center_m != (0., 0.) or arc.start_rad or not 0 < arc.sweep_rad <= pi
                    or self.initial_x != (1., 0., 0.)):
                raise ValueError("Explicit spline spans required outside the standard sector")
        elif integer(self.spans) < 3:
            raise ValueError("Use at least three spans and check convergence")

    def section(self, s_m):
        delta, roll = 0., 0.
        for a, b in zip(self.stations, self.stations[1:]):
            if a[0] <= s_m <= b[0]:
                u = (s_m-a[0])/(b[0]-a[0])
                f = u**3*(10+u*(-15+6*u))
                delta, roll = (1-f)*np.array(a[1:])+f*np.array(b[1:])
                break
        return self.line.frame(s_m, initial_x=self.initial_x, roll_rad=roll), delta

    def resolve(self, guide):
        if guide.start_m != 0. or guide.stop_m != self.line.length_m:
            raise ValueError("Use arclength from zero through the full guide length")
        if self.spans is None:
            if self.line.path.segments[0].radius_m <= guide.aperture_m+2*guide.profile.radius_m:
                raise ValueError("Inside pole folds at bend axis")
        if any((guide.aperture_m+guide.profile.radius_m+delta)*sin(pi/(2*guide.order))
               <= guide.profile.radius_m for _, delta, _ in self.stations):
            raise ValueError("Insufficient nominal spacing")
        self.section(guide.stop_m)
        return self

    def body(self, guide, segment, i):
        a = guide.profile.radius_m
        x, y = circle_direction(guide.angle_rad+i*pi/guide.order)
        name = segment.label(f"rod_{i}")
        d = guide.aperture_m+a
        if self.spans is None:
            radius = self.line.path.segments[0].radius_m
            c, s = circle_direction(segment.start_m/radius)
            shape = _sector(radius+d*x, -d*y, a, (segment.stop_m-segment.start_m)/radius)
            return Body(name, shape, Placement(((c, -s, 0.), (s, c, 0.), (0., 0., 1.))))
        # This spline defines the actual continuous conductor. Never substitute
        # disconnected cylinders or infer a certified clearance from stations.
        t = np.unique([*np.linspace(segment.start_m, segment.stop_m, self.spans+1),
                       *(k for k, _, _ in self.stations if segment.start_m < k < segment.stop_m)])
        points = []
        for u in t:
            frame, offset = self.section(u)
            points.append(frame.position(((d+offset)*x, (d+offset)*y, 0.)))
        spline = make_interp_spline(t, points)
        axis = BSplineCurve(degree=spline.k, knots=spline.t, control_points_m=spline.c)
        return Body(name, Sweep(Path((axis,)), a))
