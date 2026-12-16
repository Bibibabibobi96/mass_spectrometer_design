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


def trace_reference(source, *, field, plane_z_m, direction, duration_s=None, stop_s=None):
    """Specify a common experiment cutoff or a duration from each particle birth."""
    from scipy.integrate import solve_ivp

    if not isinstance(field, AxialField):
        raise TypeError("轴向参考追踪仅支持静态分段轴向场 AxialField")
    if direction not in {-1, 1} or (duration_s is None) == (stop_s is None):
        raise ValueError("方向须取 -1 或 +1，且须指定一个截止时刻或持续时间")
    if duration_s is not None and (not isfinite(duration_s) or duration_s <= 0):
        raise ValueError("持续时间须为有限正值")
    if stop_s is not None and (not isfinite(stop_s) or np.any(source.time_s > stop_s)):
        raise ValueError("截止须有限且不早于出生")
    plane = ObservationPlane("exit", plane_z_m)
    if not field.edges_m[0] <= plane_z_m <= field.edges_m[-1] and not any(
        np.isclose(plane_z_m, field.edges_m[[0, -1]], rtol=8e-16, atol=0)
    ):
        raise ValueError("观测面不在给定轴向场域内")
    particle_ids, times, positions, velocities, terminal = [], [], [], [], []
    for particle_id, time, position, velocity in zip(
        source.particle_id, source.time_s, source.position_m, source.velocity_m_s, strict=True
    ):
        duration = stop_s - time if stop_s is not None else duration_s
        if duration == 0:
            terminal.append(TerminalReason.DURATION)
            continue
        elapsed, state, reason = _advance(position, velocity, field, plane, direction,
                                          duration, source.species.charge_to_mass_c_kg, solve_ivp)
        terminal.append(reason)
        if reason == TerminalReason.OBSERVED:
            particle_ids.append(particle_id)
            times.append(time + elapsed)
            positions.append(state[:3])
            velocities.append(state[3:])
    count = len(times)
    return Observation((plane,), (direction,), True, particle_ids, times, positions, velocities,
                       [0] * count, [direction] * count, [1] * count, terminal,
                       method="piecewise DOP853 event", source=source)



def trace_rf_reference(source, *, field, plane, duration_s, steps_per_period=32):
    """以理想四极的固定横向孔径为损失界，追踪首次沿 +z 进入有效出口。"""
    from scipy.integrate import solve_ivp

    geometry = field.geometry
    if plane.axis != "z" or not geometry.z_min_m < plane.z_m <= geometry.z_max_m:
        raise ValueError("参考四极出口须为理想域内沿 z 的观测面")
    if not isfinite(duration_s) or duration_s <= 0 or steps_per_period < 4:
        raise ValueError("持续时间须为有限正值，且每周期至少四步")

    def exit_plane(_, state):
        return state[2] - plane.z_m

    def aperture(_, state):
        return field.clearance_m(state[:3])

    exit_plane.terminal = aperture.terminal = True
    exit_plane.direction, aperture.direction = 1, -1
    charge_to_mass = source.species.charge_to_mass_c_kg
    particle_ids, times, positions, velocities, terminal = [], [], [], [], []
    for particle_id, time, position, velocity in zip(
        source.particle_id, source.time_s, source.position_m, source.velocity_m_s, strict=True
    ):
        if not geometry.z_min_m <= position[2] < plane.z_m:
            terminal.append(TerminalReason.DOMAIN_EXIT)
            continue
        if field.clearance_m(position) <= 0:
            terminal.append(TerminalReason.LOST)
            continue
        if velocity[2] <= 0:
            raise ValueError("参考四极追踪仅支持沿 +z 注入")

        def derivative(elapsed_s, state):
            acceleration = charge_to_mass * field.electric_v_m(state[:3], time + elapsed_s)
            return (*state[3:], *acceleration)

        result = solve_ivp(
            derivative, (0.0, duration_s), np.concatenate((position, velocity)), method="DOP853",
            events=(exit_plane, aperture), max_step=field.drive.period_s / steps_per_period,
            rtol=2e-10, atol=(1e-13, 1e-13, 1e-13, 1e-7, 1e-7, 1e-7),
        )
        if not result.success:
            raise RuntimeError(f"理想四极 DOP853 追踪失败：{result.message}")
        if result.t_events[0].size:
            state = result.y_events[0][0]
            state[2] = plane.z_m
            if plane.contains(state[:3]):
                particle_ids.append(particle_id)
                times.append(time + result.t_events[0][0])
                positions.append(state[:3])
                velocities.append(state[3:])
                terminal.append(TerminalReason.OBSERVED)
            else:
                terminal.append(TerminalReason.LOST)
        elif result.t_events[1].size:
            terminal.append(TerminalReason.LOST)
        else:
            terminal.append(TerminalReason.DURATION)
    count = len(times)
    return Observation((plane,), (1,), True, particle_ids, times, positions, velocities,
                       [0] * count, [1] * count, [1] * count, terminal,
                       method="ideal quadrupole DOP853 event", source=source)
