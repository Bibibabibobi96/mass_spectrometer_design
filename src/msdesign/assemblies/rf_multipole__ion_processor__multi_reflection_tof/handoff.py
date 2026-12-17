"""Clock and frame checks for the RF–IP–MR research."""

import numpy as np

from ...geometry.placement import Placement
from ...particles.release import id64
from ...physics.quantities import real64, vector


IP_COMPATIBLE_FRAME = Placement([[0, 0, -1], [1, 0, 0], [0, -1, 0]], [0, 0, 0.0098])


def local_position(placement, point_m):
    return (np.asarray(point_m, dtype=np.float64) - placement.translation_m) @ placement.rotation


def check_connection(upstream, downstream, *, position_tolerance_m, angular_tolerance):
    """Check nominated interface centers and forward directions in the assembly frame."""
    for (pose, point, normal) in (upstream, downstream):
        if not (np.isfinite(point).all() and np.asarray(point).shape == (3,)
                and np.asarray(normal).shape == (3,)
                and np.isclose(np.linalg.norm(normal), 1, rtol=0, atol=1e-12)):
            raise ValueError("接口需要有限三维中心和单位法向")
    if not (np.isfinite([position_tolerance_m, angular_tolerance]).all()
            and position_tolerance_m >= 0 and angular_tolerance >= 0):
        raise ValueError("接口公差须为有限非负值")
    left, lp, ln = upstream
    right, rp, rn = downstream
    gap = np.linalg.norm(left.position(lp) - right.position(rp))
    angle = np.linalg.norm(left.velocity(ln) - right.velocity(rn))
    if gap > position_tolerance_m or angle > angular_tolerance:
        raise ValueError("接口中心或有向法向不相容")
    return float(gap), float(angle)


def ordered_arrivals(source, observations, selections):
    """Require the selected interfaces to occur in forward order for every original ID."""
    last = source.time_s
    counts = []
    for observation, selection in zip(observations, selections, strict=True):
        observation.require_recorded_window()
        selected = observation.select(crossing=1, **selection)
        selected.source.require_same_births(source)
        plane = selected.planes[selected.selected_plane]
        if np.any(selected.velocity_m_s[:, plane.axis_index] * selected.selected_direction <= 0):
            raise ValueError("观测事件方向与真实速度不一致")
        rows = selected.parent_rows
        if len(np.unique(rows)) != len(rows) or not np.all(selected.time_s >= last[rows]):
            raise ValueError("跨段事件重复、缺少上游事件或时序反向")
        last = np.full_like(last, np.nan)
        last[rows] = selected.time_s
        counts.append(len(rows))
    return tuple(counts)


def prepare_prefix_check(source, first, *, before_s, position_atol_m, velocity_atol_m_s, required_keys):
    """先核实预飞的触发前采样，返回只需接收重放采样的比较函数。"""
    before_s, position_atol_m, velocity_atol_m_s = map(real64, (before_s, position_atol_m, velocity_atol_m_s))
    if min(position_atol_m, velocity_atol_m_s) < 0:
        raise ValueError("前缀截止时刻与公差须有限，且公差非负")

    expected = [(id64(pid), real64(t)) for pid, t in required_keys]
    rows = source.rows_for((pid for pid, _ in expected), coverage="events")
    if any(t < source.time_s[row] for (_, t), row in zip(expected, rows, strict=True)):
        raise ValueError("前缀采样时刻早于出生")
    required = {key for key in expected if key[1] < before_s}
    if not required or len(set(expected)) != len(expected):
        raise ValueError("须预先规定非空、唯一的触发前公共采样")

    def prefix(rows):
        result = {}
        for particle, time, position, velocity in rows:
            key = id64(particle), real64(time)
            if time < before_s:
                if key in result:
                    raise ValueError("公共前缀包含重复 ID/时刻")
                try:
                    result[key] = vector(position, 3), vector(velocity, 3)
                except ValueError as error:
                    raise ValueError("公共前缀状态须为有限三维向量") from error
        return result

    left = prefix(first)
    if left.keys() != required:
        raise ValueError("预飞采样与预先规定的公共采样不符")

    def compare(second):
        right = prefix(second)
        if left.keys() != right.keys():
            raise ValueError("两次追踪的脉冲前公共采样范围不同")
        for key in left:
            for a, b, atol in zip(left[key], right[key], (position_atol_m, velocity_atol_m_s), strict=True):
                if not np.allclose(a, b, rtol=0, atol=atol):
                    raise ValueError(f"脉冲前公共状态偏差：{key}")

    return compare


def check_prefix(source, first, second, *, before_s, position_atol_m, velocity_atol_m_s, required_keys):
    """两份记录都已有时，按原 ID 和绝对采样时刻比较触发前的位置与速度。"""
    compare = prepare_prefix_check(source, first, before_s=before_s, position_atol_m=position_atol_m,
                                   velocity_atol_m_s=velocity_atol_m_s, required_keys=required_keys)
    compare(second)
