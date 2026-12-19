"""Spatial requirements in SI. No mesh settings, software or pass/fail tolerances."""

from dataclasses import dataclass, field, replace

import numpy as np

from ..geometry.extent import Extent
from ..geometry.placement import Placement
from ..physics.quantities import real64, vector


@dataclass(frozen=True)
class Resolution:
    spacing_m: tuple[float, float, float]
    quantity: str = "volume"
    axes: Placement = field(default_factory=Placement)

    def __post_init__(self):
        h = vector(self.spacing_m, 3)
        if min(h) <= 0 or self.quantity not in ("volume", "surface", "evaluation"):
            raise ValueError("须指定体、表面或求值的三个正尺度")
        if type(self.axes) is not Placement or np.any(self.axes.translation_m):
            raise ValueError("尺度方向只取旋转")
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
            raise ValueError("局部要求须给出所属实例或装配、特征、区域和尺度")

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
            raise ValueError("必须明确整体要求，未知的局部需求不能记为空")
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

    def volume_limits(self, domain: Extent):
        """Conservative isotropic realization for volume meshes. Keep the original requests."""
        if self.overall.quantity != "volume" or any(r.target.quantity != "volume" for r in self.refinements):
            raise ValueError("体网格不能替代表面离散或求值要求")
        base = min(self.overall.spacing_m)
        limits = {}
        for item in self.refinements:
            if not domain.encloses(item.region):
                raise ValueError(f"{item.owner} 的要求超出求场范围")
            h = min(item.target.spacing_m)
            if h < limits.get(item.region, base):
                limits[item.region] = h
        return base, tuple(sorted(limits.items()))
