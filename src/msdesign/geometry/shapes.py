"""以实验坐标指定有效观测面。"""

from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, real64, vector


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
        object.__setattr__(self, "z_m", real64(self.z_m))
        if not all(isinstance(value, str) and value.strip() for value in (self.name, self.instance)):
            raise ValueError("观测面须有实例、名称和有限坐标")
        if self.radius_m is not None:
            object.__setattr__(self, "radius_m", real64(self.radius_m))
            if self.radius_m <= 0:
                raise ValueError("有效半径须为有限正值")
        if self.axis not in ("x", "y", "z"):
            raise ValueError("观测面轴须为 x、y 或 z")
        object.__setattr__(self, "center_m", vector(self.center_m, 2))
        if self.half_widths_m is not None:
            widths = vector(self.half_widths_m, 2)
            if self.radius_m is not None or min(widths) <= 0:
                raise ValueError("矩形有效面须仅指定两个正半宽")
            object.__setattr__(self, "half_widths_m", widths)

    @property
    def axis_index(self):
        return "xyz".index(self.axis)

    def contains(self, position_m):
        points = array64(position_m)
        if points.shape[-1:] != (3,):
            raise ValueError("观测面查询点须有三个坐标")
        transverse = np.delete(points, self.axis_index, axis=-1) - self.center_m
        if self.half_widths_m is not None:
            return np.all(np.abs(transverse) <= self.half_widths_m, axis=-1)
        if self.radius_m is not None:
            return np.hypot(transverse[..., 0], transverse[..., 1]) <= self.radius_m
        return np.ones(transverse.shape[:-1], dtype=bool)

