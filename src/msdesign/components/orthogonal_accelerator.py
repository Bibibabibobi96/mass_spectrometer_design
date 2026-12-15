"""正交加速器的二区轴向场。"""

import numpy as np

from ..fields.electric import AxialField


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

