"""Parametric geometry in local SI coordinates, independent of CAD and solvers."""

from dataclasses import dataclass
from functools import cached_property
from itertools import groupby

import numpy as np
from scipy.interpolate import BSpline

from ..physics.quantities import array64, integer, real64
from .placement import scale_factor


@dataclass(frozen=True, kw_only=True)
class BSplineCurve:
    """Continuous clamped, non-rational B-spline. Repeated knots encode multiplicity."""

    degree: int
    knots: tuple[float, ...]
    control_points_m: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        degree = integer(self.degree)
        knots = tuple(map(real64, self.knots))
        points = array64(self.control_points_m)
        if points.ndim != 2 or points.shape[1] not in (2, 3):
            raise ValueError("控制点须为同维的二维或三维坐标")
        if degree < 1 or len(points) <= degree or len(knots) != len(points) + degree + 1:
            raise ValueError("样条次数、节点数和控制点数不符")
        if any(b < a for a, b in zip(knots, knots[1:])):
            raise ValueError("节点须按非降序排列")
        counts = [len(list(group)) for _, group in groupby(knots)]
        if (len(counts) < 2 or counts[0] != degree + 1 or counts[-1] != degree + 1
                or any(count > degree for count in counts[1:-1])):
            raise ValueError("仅支持端点夹持、内部连续的样条")
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "control_points_m", tuple(map(tuple, points.tolist())))

    @property
    def parameter_range(self):
        return self.knots[0], self.knots[-1]

    @cached_property
    def _spline(self):
        return BSpline(self.knots, self.control_points_m, self.degree, extrapolate=False)

    def position_m(self, parameter):
        """One coordinate vector or an array of vectors at the requested parameters."""
        t = array64(parameter)
        low, high = self.parameter_range
        if np.any((t < low) | (t > high)):
            raise ValueError("曲线参数超出定义域")
        return self._spline(t)

    def scaled(self, factor):
        return BSplineCurve(degree=self.degree, knots=self.knots,
                            control_points_m=np.multiply(self.control_points_m, scale_factor(factor)))
