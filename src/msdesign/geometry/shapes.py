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

    def __post_init__(self):
        if not self.name or not self.instance or not isfinite(self.z_m):
            raise ValueError("观测面须有实例、名称和有限坐标")
        if self.radius_m is not None and (not isfinite(self.radius_m) or self.radius_m <= 0):
            raise ValueError("有效半径须为有限正值")
        if self.axis not in ("x", "y", "z"):
            raise ValueError("观测面轴须为 x、y 或 z")

    @property
    def axis_index(self):
        return "xyz".index(self.axis)

    def contains(self, position_m):
        transverse = np.delete(position_m, self.axis_index)
        return self.radius_m is None or np.hypot(*transverse) <= self.radius_m

