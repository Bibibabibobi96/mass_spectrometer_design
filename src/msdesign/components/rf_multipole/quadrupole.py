"""四极圆杆几何与独立的理想双曲四极空间响应。"""

from dataclasses import dataclass

import numpy as np

from ...fields.drive import RFDrive
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.solids import Cylinder
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import real64, vector


@dataclass(frozen=True)
class CircularQuadrupole:
    """有限长圆杆，x 方向一组、y 方向一组。"""

    inscribed_radius_m: float
    rod_radius_m: float
    rod_z_min_m: float
    rod_z_max_m: float

    def __post_init__(self):
        for name in ("inscribed_radius_m", "rod_radius_m", "rod_z_min_m", "rod_z_max_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if min(self.inscribed_radius_m, self.rod_radius_m) <= 0 or self.rod_z_min_m >= self.rod_z_max_m:
            raise ValueError("四极几何须有有限正半径和非空的轴向区间")
        if np.sqrt(2) * (self.inscribed_radius_m + self.rod_radius_m) <= 2 * self.rod_radius_m:
            raise ValueError("相邻的圆杆相交")

    @property
    def rod_centers_xy_m(self):
        offset = self.inscribed_radius_m + self.rod_radius_m
        return ((offset, 0.0), (-offset, 0.0), (0.0, offset), (0.0, -offset))

    @property
    def electrodes(self):
        names = ("x_plus", "x_minus", "y_plus", "y_minus")
        rod = Cylinder(self.rod_radius_m, self.rod_z_max_m - self.rod_z_min_m)
        return tuple(Electrode(Body(name, rod, Placement(translation_m=(*xy, self.rod_z_min_m))), group)
                     for name, group, xy in zip(names, ("x", "x", "y", "y"), self.rod_centers_xy_m, strict=True))

    @property
    def planes(self):
        return (ObservationPlane.axial("entrance", self.rod_z_min_m, radius_m=self.inscribed_radius_m),
                ObservationPlane.axial("exit", self.rod_z_max_m, radius_m=self.inscribed_radius_m))


@dataclass(frozen=True)
class IdealQuadrupole:
    """理想双曲电极的轴向不变模型，限于给定圆形有效孔径。"""

    inscribed_radius_m: float
    z_min_m: float
    z_max_m: float

    def __post_init__(self):
        for name in ("inscribed_radius_m", "z_min_m", "z_max_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.inscribed_radius_m <= 0 or self.z_min_m >= self.z_max_m:
            raise ValueError("理想四极须有有限正孔径和非空轴向区间")

    def driven_by(self, drive: RFDrive):
        return DrivenQuadrupole(self, drive)


@dataclass(frozen=True)
class DrivenQuadrupole:
    geometry: IdealQuadrupole
    drive: RFDrive

    def __post_init__(self):
        if not isinstance(self.geometry, IdealQuadrupole) or not isinstance(self.drive, RFDrive):
            raise ValueError("理想四极模型需要孔径几何和 RF 驱动")

    def potential_v(self, position_m, time_s):
        x, y, _ = vector(position_m, 3)
        return self.drive.voltage_v(time_s) * (x * x - y * y) / self.geometry.inscribed_radius_m**2

    def electric_v_m(self, position_m, time_s):
        x, y, _ = vector(position_m, 3)
        scale = 2 * self.drive.voltage_v(time_s) / self.geometry.inscribed_radius_m**2
        return np.array([-scale * x, scale * y, 0.0])

    def clearance_m(self, position_m):
        x, y, _ = vector(position_m, 3)
        return self.geometry.inscribed_radius_m - np.hypot(x, y)
