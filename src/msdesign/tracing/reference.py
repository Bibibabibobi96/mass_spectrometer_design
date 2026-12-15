"""真空静态轴向参考追踪，逐段定位 DOP853 事件。"""

from math import isfinite

import numpy as np

from ..fields.electric import AxialField
from ..geometry.shapes import ObservationPlane
from .observations import Observation
from .terminal import TerminalReason


def _advance(particle, velocity, field, plane, direction, duration_s, charge_to_mass, solve_ivp):
    edges = field.edges_m
    state = np.concatenate((particle, velocity))
    z = state[2]
    if z < edges[0] or z > edges[-1]:
        return 0.0, state, TerminalReason.DOMAIN_EXIT
    # 从界面出生且速度为零时，取两侧一致的加速方向。
    right = int(np.searchsorted(edges, z, side="right") - 1)
    left = int(np.searchsorted(edges, z, side="left") - 1)
    if state[5] == 0:
        left_ez = field.ez_v_m[left] if left >= 0 else None
        right_ez = field.ez_v_m[right] if right < len(field.ez_v_m) else None
        accelerations = [charge_to_mass * value for value in (left_ez, right_ez)
                         if value is not None]
        if len(set(np.sign(accelerations))) > 1:
            raise ValueError("参考追踪不支持在场突变面静止出生且两侧加速度方向不一致")
        sign = np.sign(accelerations[0])
        if sign == 0:
            return 0.0, state, TerminalReason.STATIONARY
    else:
        sign = np.sign(state[5])
    segment = right if sign > 0 else left
    elapsed = 0.0
    while 0 <= segment < len(field.ez_v_m):
        edge = edges[segment + int(sign > 0)]
        acceleration = charge_to_mass * field.ez_v_m[segment]
        z = state[2]
        target = (direction == sign and sign * (plane.z_m - z) > 0
                  and (sign * (edge - plane.z_m) >= 0
                       or np.isclose(edge, plane.z_m, rtol=8e-16, atol=0)))
        destination = plane.z_m if target else edge
        destination = edge if np.isclose(edge, destination, rtol=8e-16, atol=0) else destination

        def derivative(_, values):
            return (*values[3:], 0.0, 0.0, acceleration)

        def arrival(_, values):
            return values[2] - destination

        arrival.terminal = True
        arrival.direction = sign
        events = [arrival]
        if acceleration * sign < 0:
            def turn(_, values):
                return values[5]

            turn.terminal = True
            turn.direction = -sign
            events.append(turn)

        result = solve_ivp(derivative, (elapsed, duration_s), state, method="DOP853",
                           events=events, rtol=2e-12,
                           atol=(1e-14, 1e-14, 1e-14, 1e-9, 1e-9, 1e-9))
        if not result.success:
            raise RuntimeError(f"轴向 DOP853 追踪失败：{result.message}")
        elapsed = float(result.t[-1])
        state = result.y[:, -1]
        if len(events) == 2 and result.t_events[1].size:
            raise ValueError("参考追踪仅支持单调轴向运动，粒子在域内转向")
        if not result.t_events[0].size:
            return elapsed, state, TerminalReason.DURATION
        state[2] = destination
        if target and state[5] * direction > 0:
            state[2] = plane.z_m
            return elapsed, state, TerminalReason.OBSERVED
        if state[5] * sign <= 0:
            raise ValueError("参考追踪仅支持单调轴向运动，粒子在边界停住")
        segment += int(sign)
        if elapsed >= duration_s:
            return elapsed, state, TerminalReason.DURATION
    return elapsed, state, TerminalReason.DOMAIN_EXIT


def trace_reference(source, *, field, plane_z_m, direction, duration_s):
    from scipy.integrate import solve_ivp

    if not isinstance(field, AxialField):
        raise TypeError("轴向参考追踪仅支持静态分段轴向场 AxialField")
    if direction not in {-1, 1} or not isfinite(duration_s) or duration_s <= 0:
        raise ValueError("方向须取 -1 或 +1，持续时间须为有限正值")
    plane = ObservationPlane("exit", plane_z_m)
    if not field.edges_m[0] <= plane_z_m <= field.edges_m[-1] and not any(
        np.isclose(plane_z_m, field.edges_m[[0, -1]], rtol=8e-16, atol=0)
    ):
        raise ValueError("观测面不在给定轴向场域内")
    particle_ids, times, positions, velocities, terminal = [], [], [], [], []
    for particle_id, time, position, velocity in zip(
        source.particle_id, source.time_s, source.position_m, source.velocity_m_s, strict=True
    ):
        elapsed, state, reason = _advance(position, velocity, field, plane, direction,
                                          duration_s, source.species.charge_to_mass_c_kg, solve_ivp)
        terminal.append(reason)
        if reason == TerminalReason.OBSERVED:
            particle_ids.append(particle_id)
            times.append(time + elapsed)
            positions.append(state[:3])
            velocities.append(state[3:])
    count = len(times)
    return Observation((plane,), (direction,), True, particle_ids, times, positions, velocities,
                       [0] * count, [direction] * count, [1] * count, terminal,
                       method="piecewise DOP853 event")

