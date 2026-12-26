"""Circular sectors and continuous round conductors on transported sections."""

from dataclasses import dataclass, field
from functools import cached_property
from math import pi, sin

import numpy as np
from scipy.interpolate import make_interp_spline

from ...geometry.centerline import Centerline
from ...geometry.curves import Arc, BSplineCurve, Line, Path
from ...geometry.electrodes import Body
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Cylinder, Moved, Revolve, Sweep
from ...physics.quantities import circle_direction, integer, paired_direction, real64, vector
from .layout import Segment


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


def _line_axis(route, path):
    # Translating a lone arc preserves its length, tangents and all segment joins.
    return len(route.line.path.segments) == 1 and path[:4] == ("path", "segments", 0, "center_m")


def _station_axis(route, path):
    i, column = path
    return i != 0 and (column != 0 or i < len(route.stations)-1)


@dataclass(frozen=True)
class CircularBend:
    """One editable arc with optional tangent leads. Breaks are centered on the joins."""
    radius_m: float
    sweep_rad: float
    inlet_m: float = 0.
    outlet_m: float = 0.
    gap_m: float = field(default=0., metadata={"sweep": lambda route, path: route.gap_m > 0})
    name: str = ""

    def __post_init__(self):
        for k in ("radius_m", "sweep_rad", "inlet_m", "outlet_m", "gap_m"):
            object.__setattr__(self, k, real64(getattr(self, k)))
        if self.gap_m < 0 or self.gap_m and (self.name or not (self.inlet_m or self.outlet_m)):
            raise ValueError("Use a positive break only for separate lead and bend banks")

    @cached_property
    def path(self):
        return AlongPath.circular(self.radius_m, self.sweep_rad, inlet_m=self.inlet_m, outlet_m=self.outlet_m)

    @property
    def line(self):
        return self.path.line

    def banks(self):
        if not self.gap_m:
            return (Segment(self.name, 0., self.line.length_m),)
        names = (["inlet"] if self.inlet_m else []) + ["bend"] + (["outlet"] if self.outlet_m else [])
        edges, half = self.line.span_edges_m, self.gap_m/2
        return tuple(Segment(k, a + (half if i else 0.), b - (half if i+1 < len(names) else 0.))
                     for i, (k, a, b) in enumerate(zip(names, edges, edges[1:])))


@dataclass(frozen=True)
class AlongPath:
    """Station offsets are (arclength, change of center radius, roll) in SI."""
    line: Centerline = field(metadata={"sweep": _line_axis})
    initial_x: tuple = field(metadata={"sweep": False})
    stations: tuple = field(default=(), metadata={"sweep": _station_axis})
    spans: int | None = None

    @classmethod
    def circular(cls, radius_m, sweep_rad, *, inlet_m=0., outlet_m=0.):
        inlet, outlet = real64(inlet_m), real64(outlet_m)
        if not 0 < sweep_rad <= pi or min(inlet, outlet) < 0:
            raise ValueError("Choose a positive bend through at most a half turn and nonnegative leads")
        arc = Arc((0., 0.), radius_m, 0., sweep_rad)
        parts = [arc]
        if inlet:
            parts.insert(0, Line((radius_m, -inlet), arc.position_m(0.)))
        if outlet:
            c, s = circle_direction(sweep_rad)
            end = arc.position_m(1.)
            parts.append(Line(end, end+outlet*np.array([-s, c])))
        return cls(Centerline(Path(parts)), (1., 0., 0.))

    def __post_init__(self):
        object.__setattr__(self, "initial_x", vector(self.initial_x, 3))
        keys = tuple(vector(k, 3) for k in self.stations)
        object.__setattr__(self, "stations", keys)
        if keys and (keys[0] != (0., 0., 0.) or keys[-1][0] != self.line.length_m
                     or any(a[0] >= b[0] for a, b in zip(keys, keys[1:]))):
            raise ValueError("Start at (0,0,0) and cover the full path in order")
        if self.spans is None:
            tangent, _ = self.line.tangent_curvature(0., side="right")
            if (keys or not np.allclose(self.initial_x, [tangent[1], -tangent[0], 0.], atol=1e-14, rtol=0.)
                    or not all((type(p) is Arc and abs(p.sweep_rad) <= pi)
                               or (type(p) is Line and len(p.start_m) == 2) for p in self.line.path.segments)):
                raise ValueError("Choose spline spans or planar lines and arcs with x to the right")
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
        if self.spans is None and any(type(p) is Arc and p.radius_m <= guide.aperture_m+2*guide.profile.radius_m
                                      for p in self.line.path.segments):
            raise ValueError("Inside pole folds at bend axis")
        if any((guide.aperture_m+guide.profile.radius_m+delta)*sin(pi/(2*guide.order))
               <= guide.profile.radius_m for _, delta, _ in self.stations):
            raise ValueError("Insufficient nominal spacing")
        self.section(guide.stop_m)
        return self

    def _planar(self, segment, x, y, a):
        pieces = []
        for part, lo, hi in zip(self.line.path.segments, self.line.span_edges_m, self.line.span_edges_m[1:]):
            start, end = max(lo, segment.start_m), min(hi, segment.stop_m)
            if end <= start:
                continue
            if isinstance(part, Line):
                frame, _ = self.section(start)
                shape = Cylinder(a, end-start)
                pose = Placement(frame.rotation, frame.position((x, y, 0.)))
            else:
                sense = np.sign(part.sweep_rad)
                angle = part.start_rad+sense*((start if sense > 0 else end)-lo)/part.radius_m
                c, s = circle_direction(angle)
                shape = _sector(part.radius_m+sense*x, -y, a, (end-start)/part.radius_m)
                pose = Placement(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)), (*part.center_m, 0.))
            pieces.append(Moved(shape, pose))
        if len(pieces) == 1:
            return pieces[0].shape, pieces[0].placement
        return Boolean("union", pieces[0], tuple(pieces[1:])), Placement()

    def body(self, guide, segment, i):
        a = guide.profile.radius_m
        x, y = paired_direction(guide.order, i, guide.angle_rad)
        name = segment.label(f"rod_{i}")
        d = guide.aperture_m+a
        if self.spans is None:
            return Body(name, *self._planar(segment, d*x, d*y, a))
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
