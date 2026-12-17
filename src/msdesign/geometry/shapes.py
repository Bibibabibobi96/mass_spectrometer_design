"""Oriented observation planes in local or experiment coordinates."""

from dataclasses import dataclass, replace
from math import atan2

import numpy as np

from ..physics.quantities import real64, vector
from .placement import scale_points, unit_vector, xyz


@dataclass(frozen=True)
class ObservationPlane:
    """The normal sets the positive crossing direction. A rectangle has a first edge axis."""
    name: str
    center_m: tuple[float, float, float]
    instance: str = "default"
    normal: tuple[float, float, float] = (0., 0., 1.)
    radius_m: float | None = None
    half_widths_m: tuple[float, float] | None = None
    width_axis: tuple[float, float, float] | None = None

    def __post_init__(self):
        if not all(isinstance(value, str) and value.strip() for value in self.key):
            raise ValueError("观测面须有实例和名称")
        object.__setattr__(self, "center_m", vector(self.center_m, 3))
        object.__setattr__(self, "normal", unit_vector(self.normal))
        if self.radius_m is not None:
            object.__setattr__(self, "radius_m", real64(self.radius_m))
            if self.radius_m <= 0:
                raise ValueError("有效半径须为有限正值")
        if self.half_widths_m is not None:
            widths = vector(self.half_widths_m, 2)
            if self.radius_m is not None or min(widths) <= 0 or self.width_axis is None:
                raise ValueError("矩形须指定两个正半宽和第一轴，不得同时指定半径")
            axis = unit_vector(self.width_axis)
            if abs(np.dot(axis, self.normal)) > 1e-12:
                raise ValueError("矩形第一轴须与法向正交")
            object.__setattr__(self, "half_widths_m", widths)
            object.__setattr__(self, "width_axis", axis)
        elif self.width_axis is not None:
            raise ValueError("仅矩形需要第一轴")

    @classmethod
    def axial(cls, name, z_m, instance="default", *, center_xy_m=(0., 0.), radius_m=None, half_widths_m=None):
        return cls(name, (*center_xy_m, z_m), instance, radius_m=radius_m, half_widths_m=half_widths_m,
                   width_axis=None if half_widths_m is None else (1., 0., 0.))

    @property
    def key(self):
        return self.instance, self.name

    @property
    def z_m(self):
        if self.normal != (0., 0., 1.):
            raise ValueError("轴向计算仅支持法向为正 z 的观测面")
        return self.center_m[2]

    def placed(self, pose, *, instance):
        return replace(self, instance=instance, center_m=pose.position(self.center_m),
                       normal=pose.vector(self.normal),
                       width_axis=None if self.width_axis is None else pose.vector(self.width_axis))

    def scaled(self, factor, *, origin_m=(0., 0., 0.)):
        center = scale_points(self.center_m, factor=factor, origin_m=origin_m)
        factor = float(factor)
        return replace(self, center_m=center,
                       radius_m=None if self.radius_m is None else self.radius_m * factor,
                       half_widths_m=None if self.half_widths_m is None else np.multiply(self.half_widths_m, factor))

    def signed_distance_m(self, positions):
        points = xyz(positions)
        if self.normal == (0., 0., 1.):
            return points[..., 2] - self.center_m[2]
        return (points - self.center_m) @ self.normal

    def in_aperture(self, positions):
        """Test the transverse projection, including the aperture edge, independent of depth."""
        delta = xyz(positions) - self.center_m
        if self.width_axis is not None:
            u, v = self.width_axis, np.cross(self.normal, self.width_axis)
            a, b = self.half_widths_m
            return (np.abs(delta @ u) <= a) & (np.abs(delta @ v) <= b)
        if self.radius_m is not None:
            return np.linalg.norm(np.cross(delta, self.normal), axis=-1) <= self.radius_m
        return np.ones(delta.shape[:-1], dtype=bool)


def check_connection(upstream, downstream, *, position_tolerance_m, angular_tolerance_rad,
                     offset_m=(0., 0., 0.)):
    """Check signed centre displacement and co-directed normals in a shared frame."""
    tolerance, angular = real64(position_tolerance_m), real64(angular_tolerance_rad)
    if min(tolerance, angular) < 0:
        raise ValueError("接口公差须非负")
    displacement = np.subtract(downstream.center_m, upstream.center_m)
    residual = float(np.linalg.norm(displacement - vector(offset_m, 3)))
    a, b = upstream.normal, downstream.normal
    angle = atan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))
    if residual > tolerance or angle > angular:
        raise ValueError("接口中心位移或有向法向不符")
    return residual, angle

