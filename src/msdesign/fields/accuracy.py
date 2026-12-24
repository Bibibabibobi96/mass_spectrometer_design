"""Spatial requirements in SI. No mesh settings, software or pass/fail tolerances."""

from dataclasses import dataclass, field, replace
from typing import Literal, get_args

import numpy as np

from ..geometry.extent import Extent
from ..geometry.placement import Placement
from ..physics.quantities import real64, vector


Quantity = Literal["volume", "surface", "evaluation"]


@dataclass(frozen=True)
class Resolution:
    spacing_m: tuple[float, float, float]
    quantity: Quantity = "volume"
    axes: Placement = field(default_factory=Placement)

    def __post_init__(self):
        h = vector(self.spacing_m, 3)
        if min(h) <= 0 or self.quantity not in get_args(Quantity):
            raise ValueError("Specify three positive volume, surface or evaluation scales")
        if type(self.axes) is not Placement or np.any(self.axes.translation_m):
            raise ValueError("Use rotation only for scale direction")
        object.__setattr__(self, "spacing_m", h)

    @classmethod
    def isotropic(cls, spacing_m, *, quantity="volume"):
        return cls((real64(spacing_m),)*3, quantity)


@dataclass(frozen=True)
class Refinement:
    owner: tuple[str, str]
    region: Extent
    target: Resolution

    def __post_init__(self):
        if (type(self.owner) is not tuple or len(self.owner) != 2 or
                any(type(v) is not str or not v.strip() for v in self.owner)
                or type(self.region) is not Extent or type(self.target) is not Resolution):
            raise ValueError("Specify owner, feature, region and local scale")

    def placed(self, pose, *, instance):
        axes = Placement(pose.rotation @ self.target.axes.rotation)
        return Refinement((instance, self.owner[1]), self.region.placed(pose), replace(self.target, axes=axes))


@dataclass(frozen=True)
class FieldAccuracy:
    overall: Resolution
    refinements: tuple[Refinement, ...] = ()

    def __post_init__(self):
        items = tuple(self.refinements)
        if type(self.overall) is not Resolution or any(type(r) is not Refinement for r in items):
            raise ValueError("Specify global requirements and distinguish missing from absent local requirements")
        object.__setattr__(self, "refinements", items)

    def at(self, point_m):
        """Keep unlike quantities and orientations separate. Order never changes the limits."""
        p = vector(point_m, 3)
        targets = [self.overall, *(r.target for r in self.refinements if r.region.contains(p))]
        grouped = {}
        for target in targets:
            key = target.quantity, tuple(target.axes.rotation.flat)
            if key in grouped:
                target = replace(target, spacing_m=np.minimum(target.spacing_m, grouped[key].spacing_m))
            grouped[key] = target
        return tuple(grouped[key] for key in sorted(grouped))

    def including(self, owner, bounds_m, target):
        """Add measured spatial support without discarding earlier geometry requirements."""
        additions = (Refinement(owner, Extent(*box), target) for box in bounds_m)
        return replace(self, refinements=tuple(dict.fromkeys((*self.refinements, *additions))))

    def cartesian_limits(self, domain: Extent):
        """Honor signed axis permutations, conservatively isotropize oblique directions."""
        if self.overall.quantity != "volume" or any(r.target.quantity != "volume" for r in self.refinements):
            raise ValueError("Volume mesh cannot replace surface or evaluation requirements")

        def pitch(target):
            axes = np.abs(target.axes.rotation)
            if np.all((axes == 0) | (axes == 1)):
                return tuple(axes @ target.spacing_m)
            return (min(target.spacing_m),)*3

        base = pitch(self.overall)
        limits = {}
        for item in self.refinements:
            if not domain.encloses(item.region):
                raise ValueError(f"{item.owner} requirements outside field domain")
            h = tuple(np.minimum(pitch(item.target), limits.get(item.region, base)))
            if h != base:
                limits[item.region] = h
        return base, tuple(sorted(limits.items()))

    def volume_limits(self, domain: Extent):
        """Conservative isotropic realization for volume meshes. Keep the original requests."""
        base, local = self.cartesian_limits(domain)
        return min(base), tuple((box, min(h)) for box, h in local if min(h) < min(base))
