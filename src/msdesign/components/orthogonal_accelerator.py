"""正交加速器的分段轴向场和独立一阶焦点。"""

from dataclasses import dataclass

import numpy as np

from ..fields.electric import AxialField
from ..geometry.electrodes import Electrode
from ..geometry.shapes import ObservationPlane


def focus_distance_m(birth_z_m, exit_tof_s, outward_speed_m_s):
    """无场漂移使到达时间对初始 z 的最小二乘斜率为零。负值表示虚焦点。"""
    z,t,v = (np.asarray(column,dtype=float) for column in (birth_z_m,exit_tof_s,outward_speed_m_s))
    if (z.ndim!=1 or z.size<2 or t.shape!=z.shape or v.shape!=z.shape
            or not np.isfinite([z,t,v]).all() or np.any(v<=0) or np.any(t<=0)):
        raise ValueError("焦点需要同一母群的正向出口速度和飞行时间")
    dz = z-z.mean()
    inverse = 1/v
    slope = dz @ (inverse-inverse.mean())
    if slope == 0:
        raise ValueError("没有唯一的一阶时间焦点")
    return float(-(dz @ (t-t.mean())) / slope)


def two_zone_field(*, gaps_m, potentials_v, drift_m):
    first, second = gaps_m
    left, middle, right = potentials_v
    values = np.asarray([first, second, left, middle, right, drift_m], dtype=np.float64)
    if not np.isfinite(values).all() or min(first, second) <= 0 or drift_m < 0:
        raise ValueError("电势须有限，加速间距须为正，漂移距离须为非负")
    edges = [0.0, first, first + second]
    field = [(left - middle) / first, (middle - right) / second]
    if drift_m > 0:
        edges.append(first + second + drift_m)
        field.append(0.0)
    return AxialField(edges, field)


@dataclass(frozen=True)
class ThreeZone:
    field: AxialField
    electrodes: tuple[Electrode, ...]
    potentials_v: dict
    planes: tuple[ObservationPlane, ...]

    def trace(self, source, *, tracer, stop_s, drives=None):
        return tracer(source, self.field, planes=self.planes, stop_s=stop_s,
                           voltage_drives=self.voltage_drives(drives))

    def voltage_drives(self, drives=None):
        from ..fields.drive import StaticDrive
        drives = drives or {}
        unknown = set(drives) - self.potentials_v.keys()
        if unknown:
            raise ValueError(f"未知 OA 电势组 {unknown}")
        return tuple(drives.get(name, StaticDrive(self.potentials_v[name]))
                     for name in ("repeller", "intermediate_grid_1",
                                  "intermediate_grid_2", "exit_grid"))


def three_zone(*, edges_m, potentials_v, electrodes=(), center_m=(0., 0.), half_width_m=None,
               other_potentials_v=None):
    """Three absolute axial intervals. Ideal grids are planes; frames may be supplied."""
    edges = np.asarray(edges_m, dtype=np.float64)
    values = np.asarray(potentials_v, dtype=np.float64)
    names = ("repeller", "intermediate_grid_1", "intermediate_grid_2", "exit_grid")
    if edges.shape != (4,) or values.shape != (4,) or np.any(np.diff(edges) <= 0):
        raise ValueError("三区 OA 须有四个顺序轴向坐标及四个电势")
    field = AxialField(edges, -np.diff(values) / np.diff(edges))
    widths = None if half_width_m is None else (half_width_m, half_width_m)
    planes = tuple(ObservationPlane(name, z, instance="oa", center_m=center_m, half_widths_m=widths)
                   for name, z in zip(names, edges, strict=True))
    groups = {**(other_potentials_v or {}), **dict(zip(names, values, strict=True))}
    if not all(np.isfinite(v) for v in groups.values()) or any(e.group not in groups for e in electrodes):
        raise ValueError("实体电势组须明确定义且有限")
    return ThreeZone(field, tuple(electrodes), groups, planes)
