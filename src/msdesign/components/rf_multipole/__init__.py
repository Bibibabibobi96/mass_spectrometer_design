"""四极圆杆几何与独立的理想双曲四极空间响应。"""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ...fields.drive import RFDrive


@dataclass(frozen=True)
class CircularQuadrupole:
    """有限长圆杆，x 方向一组、y 方向一组。"""

    inscribed_radius_m: float
    rod_radius_m: float
    rod_z_min_m: float
    rod_z_max_m: float

    def __post_init__(self):
        values = (self.inscribed_radius_m, self.rod_radius_m, self.rod_z_min_m, self.rod_z_max_m)
        if (not all(map(isfinite, values)) or min(values[:2]) <= 0
                or self.rod_z_min_m >= self.rod_z_max_m):
            raise ValueError("四极几何须有有限正半径和非空的轴向区间")
        if np.sqrt(2) * (self.inscribed_radius_m + self.rod_radius_m) <= 2 * self.rod_radius_m:
            raise ValueError("相邻的圆杆相交")

    @property
    def rod_centers_xy_m(self):
        offset = self.inscribed_radius_m + self.rod_radius_m
        return ((offset, 0.0), (-offset, 0.0), (0.0, offset), (0.0, -offset))


@dataclass(frozen=True)
class IdealQuadrupole:
    """理想双曲电极的轴向不变模型，限于给定圆形有效孔径。"""

    inscribed_radius_m: float
    z_min_m: float
    z_max_m: float

    def __post_init__(self):
        if (not all(map(isfinite, (self.inscribed_radius_m, self.z_min_m, self.z_max_m)))
                or self.inscribed_radius_m <= 0 or self.z_min_m >= self.z_max_m):
            raise ValueError("理想四极须有有限正孔径和非空轴向区间")

    def driven_by(self, drive: RFDrive):
        return DrivenQuadrupole(self, drive)


@dataclass(frozen=True)
class DrivenQuadrupole:
    geometry: IdealQuadrupole
    drive: RFDrive

    def potential_v(self, position_m, time_s):
        x, y, _ = position_m
        return self.drive.voltage_v(time_s) * (x * x - y * y) / self.geometry.inscribed_radius_m**2

    def electric_v_m(self, position_m, time_s):
        x, y, _ = position_m
        scale = 2 * self.drive.voltage_v(time_s) / self.geometry.inscribed_radius_m**2
        return np.array([-scale * x, scale * y, 0.0])

    def clearance_m(self, position_m):
        x, y, _ = position_m
        return self.geometry.inscribed_radius_m - np.hypot(x, y)

