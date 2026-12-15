"""以实验坐标指定有效观测面。"""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class ObservationPlane:
    name: str
    z_m: float
    instance: str = "default"
    radius_m: float | None = None
    axis: str = "z"
    center_m: tuple[float, float] = (0.0, 0.0)
    half_widths_m: tuple[float, float] | None = None

    def __post_init__(self):
        if not self.name or not self.instance or not isfinite(self.z_m):
            raise ValueError("观测面须有实例、名称和有限坐标")
        if self.radius_m is not None and (not isfinite(self.radius_m) or self.radius_m <= 0):
            raise ValueError("有效半径须为有限正值")
        if self.axis not in ("x", "y", "z"):
            raise ValueError("观测面轴须为 x、y 或 z")
        center = tuple(self.center_m)
        if len(center) != 2 or not all(map(isfinite, center)):
            raise ValueError("有效面中心须有两个横向坐标")
        object.__setattr__(self, "center_m", center)
        if self.half_widths_m is not None:
            widths = tuple(self.half_widths_m)
            if (self.radius_m is not None or len(widths) != 2
                    or not all(isfinite(width) and width > 0 for width in widths)):
                raise ValueError("矩形有效面须仅指定两个正半宽")
            object.__setattr__(self, "half_widths_m", widths)

    @property
    def axis_index(self):
        return "xyz".index(self.axis)

    def contains(self, position_m):
        transverse = np.delete(position_m, self.axis_index, axis=-1) - self.center_m
        if self.half_widths_m is not None:
            return np.all(np.abs(transverse) <= self.half_widths_m, axis=-1)
        if self.radius_m is not None:
            return np.hypot(transverse[..., 0], transverse[..., 1]) <= self.radius_m
        return np.ones(transverse.shape[:-1], dtype=bool)

