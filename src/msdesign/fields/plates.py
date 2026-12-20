"""Independent solution of the parallel-plate problem with insulated sides."""

from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, integer, real64


@dataclass(frozen=True)
class Plate:
    gap_m: float
    width_m: float
    left_v: float
    right_v: float

    def __post_init__(self):
        for name in ("gap_m", "width_m", "left_v", "right_v"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if min(self.gap_m, self.width_m) <= 0:
            raise ValueError("Plate dimensions must be positive")

    def reference(self, points_m, *, axis):
        """Left is at coordinate zero, right at gap. Return potential and uniform E."""
        points, axis = array64(points_m), integer(axis)
        if axis not in range(3) or points.shape[-1:] != (3,):
            raise ValueError("Specify plate normal axis and 3D coordinates")
        extent = np.full(3, self.width_m)
        extent[axis] = self.gap_m
        if np.any((points < 0) | (points > extent)):
            raise ValueError("Sample outside plate domain")
        electric = np.zeros(3)
        electric[axis] = real64((self.left_v-self.right_v)/self.gap_m)
        return self.left_v - points[..., axis]*electric[axis], electric
