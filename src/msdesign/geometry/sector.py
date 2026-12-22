"""Planar annular windows, local +x at entry and signed sweep about +z."""

from dataclasses import dataclass, replace
from math import asin, pi, sqrt

import numpy as np

from .centerline import Centerline
from .curves import Arc, Line, Path
from .placement import Placement
from .measurement import Section
from .shapes import ObservationPlane, RadialSurface
from .solids import Boolean, Extrude, Moved, Revolve
from ..physics.quantities import real64


@dataclass(frozen=True)
class SectorWindow:
    inner_m: float
    outer_m: float
    height_m: float
    sweep_rad: float

    def __post_init__(self):
        for name in ("inner_m", "outer_m", "height_m", "sweep_rad"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if not (0 < self.inner_m < self.outer_m and self.height_m > 0 and 0 < abs(self.sweep_rad) <= pi):
            raise ValueError("Require increasing radii, positive height and sweep up to a half turn")

    def orbit(self, radius_m):
        r = real64(radius_m)
        if not self.inner_m < r < self.outer_m:
            raise ValueError("Reference radius must lie inside the gap")
        return Centerline(Path((Arc((0, 0), r, 0., self.sweep_rad),)))

    def path_section(self, fraction):
        arc = self.orbit((self.inner_m+self.outer_m)/2)
        return Section(arc.frame(real64(fraction)*arc.length_m, initial_x=(1., 0., 0.)))

    @property
    def frames(self):
        return {"entrance": self.path_section(0.).frame, "exit": self.path_section(1.).frame}

    @property
    def planes(self):
        half = ((self.outer_m-self.inner_m)/2, self.height_m/2)
        return tuple(ObservationPlane(key, frame.translation_m, normal=frame.rotation[:, 2],
                                      half_widths_m=half, width_axis=frame.rotation[:, 0])
                     for key, frame in self.frames.items())

    def cuts(self, placement, instance):
        """Infinite radial cutting planes and top/bottom limits. No implied material."""
        first, last = self.planes
        faces = (replace(first, normal=-np.array(first.normal)), last,
                 ObservationPlane.axial("top", self.height_m/2),
                 ObservationPlane("bottom", (0., 0., -self.height_m/2), normal=(0., 0., -1.)))
        return tuple(replace(p, half_widths_m=None, width_axis=None).placed(placement, instance=instance)
                     for p in faces)

    def cylinders(self, placement, instance):
        return tuple(RadialSurface(key, placement.translation_m, radius, placement.rotation[:, 2],
                                   instance, inward=inward)
                     for key, radius, inward in (("inner", self.inner_m, True), ("outer", self.outer_m, False)))

    def solid(self, *, spherical):
        """Concentric band cut by radial planes, with flat ends at +/- height/2."""
        a, b, h, angle = self.inner_m, self.outer_m, self.height_m/2, self.sweep_rad
        base = Placement(translation_m=(0., 0., -h))
        outer = Arc((0., 0.), b, 0., angle)
        inner = Arc((0., 0.), a, angle, -angle)
        if not spherical:
            outline = Path((outer, Line(outer.position_m(1.), inner.position_m(0.)),
                            inner, Line((a, 0.), (b, 0.))))
            return Moved(Extrude(outline, 2*h), base)
        if h >= a:
            raise ValueError("Spherical band must not include a pole")
        low, high = sqrt(a*a-h*h), sqrt(b*b-h*h)
        alpha, beta = asin(h/a), asin(h/b)
        section = Path((Line((low, -h), (high, -h)), Arc((0., 0.), b, -beta, 2*beta),
                        Line((high, h), (low, h)), Arc((0., 0.), a, alpha, -2*alpha)))
        # Oversize only the cutting tool to avoid tangential and coincident CAD faces.
        arc = Arc((0., 0.), 2*b, 0., angle)
        wedge = Path((Line((0., 0.), (2*b, 0.)), arc, Line(arc.position_m(1.), (0., 0.))))
        tool = Moved(Extrude(wedge, 4*h), Placement(translation_m=(0., 0., -2*h)))
        return Boolean("intersection", Revolve(section), (tool,))
