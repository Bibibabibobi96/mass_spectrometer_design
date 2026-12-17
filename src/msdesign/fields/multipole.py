"""Ideal 2n-pole harmonic on a cylindrical region in its axial frame."""

from dataclasses import dataclass
from math import hypot
from typing import get_args

import numpy as np

from ..physics.quantities import integer, real64, vector
from .drive import Drive
from .electric import FieldSample, FieldStatus


@dataclass(frozen=True)
class MultipoleField:
    """Potential V(t) Re[((x + iy)/r0)^n]. No end effects or material model."""

    order: int
    radius_m: float
    z_min_m: float
    z_max_m: float
    drive: Drive

    def __post_init__(self):
        object.__setattr__(self, "order", integer(self.order))
        for name in ("radius_m", "z_min_m", "z_max_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.order < 1 or self.radius_m <= 0 or self.z_min_m >= self.z_max_m:
            raise ValueError("多极场须指定正阶次、正孔径与递增的轴向范围")
        if type(self.drive) not in get_args(Drive):
            raise ValueError("多极场须指定单一模式的电压波形")

    @property
    def breaks_s(self):
        return self.drive.breaks_s

    def clearance_m(self, position_m):
        x, y, _ = vector(position_m, 3)
        return self.radius_m - hypot(x, y)

    def potential_v(self, position_m, time_s):
        x, y, _ = vector(position_m, 3)
        return self.drive.voltage_v(time_s) * ((complex(x, y)/self.radius_m)**self.order).real

    def electric_v_m(self, position_m, time_s):
        """Analytic continuation for trial steps when locating an aperture crossing."""
        x, y, _ = vector(position_m, 3)
        derivative = self.order/self.radius_m * (complex(x, y)/self.radius_m)**(self.order-1)
        return self.drive.voltage_v(real64(time_s))*np.array([-derivative.real, derivative.imag, 0.])

    def sample(self, position_m, time_s):
        x, y, z = vector(position_m, 3)
        t = real64(time_s)
        if not self.z_min_m <= z <= self.z_max_m or hypot(x, y) >= self.radius_m:
            return FieldSample(FieldStatus.OUTSIDE)
        return FieldSample(FieldStatus.VALID, self.electric_v_m((x, y, z), t))
