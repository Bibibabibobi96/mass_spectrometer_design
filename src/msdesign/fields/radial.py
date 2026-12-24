"""Source-free electrostatic solutions between two equipotential surfaces."""

from dataclasses import dataclass
from functools import cached_property
from math import log1p

import numpy as np

from ..geometry.shapes import RadialSurface
from ..physics.quantities import real64
from .query import Region, sample_regions
from .samples import FieldSample, FieldStatus


@dataclass(frozen=True)
class RadialField:
    """Concentric spheres, or coaxial infinite cylinders about an explicit axis."""

    inner_m: float
    outer_m: float
    inner_v: float
    outer_v: float
    center_m: tuple[float, float, float] = (0., 0., 0.)
    axis: tuple[float, float, float] | None = None
    instance: str = "radial"
    breaks_s = ()

    def __post_init__(self):
        for name in ("inner_m", "outer_m", "inner_v", "outer_v"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if not 0 < self.inner_m < self.outer_m:
            raise ValueError("Specify increasing positive radii")
        inner, _ = self.faces
        object.__setattr__(self, "center_m", inner.center_m)
        object.__setattr__(self, "axis", inner.axis)

    @cached_property
    def faces(self):
        return (RadialSurface("inner", self.center_m, self.inner_m, self.axis, self.instance, inward=True),
                RadialSurface("outer", self.center_m, self.outer_m, self.axis, self.instance))

    @cached_property
    def regions(self):
        return (Region(self.faces, self._analytic),)

    @cached_property
    def _scale(self):
        a, b = self.inner_m, self.outer_m
        delta = self.inner_v-self.outer_v
        return delta*a*b/(b-a) if self.axis is None else delta/log1p((b-a)/a)

    def potential_v(self, position_m, time_s):
        real64(time_s)
        if not self.regions[0].covers(position_m):
            raise ValueError("Outside radial field")
        r = np.linalg.norm(self.faces[0].radial_m(position_m))
        a = self.inner_m
        drop = (r-a)/(a*r) if self.axis is None else log1p((r-a)/a)
        return self.inner_v-self._scale*drop

    def _analytic(self, position_m, time_s):
        radial = self.faces[0].radial_m(position_m)
        r = np.linalg.norm(radial)
        if not r:
            return FieldSample(FieldStatus.OUTSIDE)
        return FieldSample(FieldStatus.VALID, self._scale*radial/r**(3 if self.axis is None else 2))

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)
