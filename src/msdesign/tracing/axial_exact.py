"""Event-driven reference for spatially and temporally piecewise constant Ez."""

from dataclasses import dataclass
from math import copysign, inf, isfinite, sqrt
from sys import float_info

import numpy as np

from ..fields.drive import PulseDrive, StaticDrive
from ..fields.electric import AxialField
from ..physics.quantities import boolean, integer, real64
from .axial_boundary import launch_zone
from .observations import Observation, resolve_plane_index
from .terminal import TerminalReason


@dataclass(frozen=True)
class Segment:
    particle_id: int
    zone: int
    start_s: float
    end_s: float
    position_m: tuple
    velocity_m_s: tuple
    acceleration_m_s2: float

    def state(self, time_s):
        return self.state_after(time_s - self.start_s)

    def state_after(self, dt):
        position = np.asarray(self.position_m) + np.asarray(self.velocity_m_s)*dt
        position[2] += self.acceleration_m_s2*dt*dt/2
        velocity = np.asarray(self.velocity_m_s).copy()
        velocity[2] += self.acceleration_m_s2*dt
        return position, velocity


@dataclass(frozen=True)
class AxialTrace:
    observation: Observation
    segments: tuple[Segment, ...]
    turns: tuple
    terminal: tuple
    event_segments: tuple[tuple[int, int], ...]
    field: AxialField
    voltage_drives: tuple[StaticDrive | PulseDrive, ...]
    stop_s: float
    backplate: bool
    stop_key: tuple[int, int] | None

    def require_conditions(self, field, *, planes, voltage_drives, stop_s, backplate, stop_on):
        """Compare the actual propagation inputs, without reading any trajectory points."""
        if self.stop_s != real64(stop_s):
            raise ValueError("轴向追踪的实验截止时刻不符")
        if self.voltage_drives != voltage_drives:
            raise ValueError("轴向追踪的电压驱动不符")
        if (not np.array_equal(self.field.edges_m, field.edges_m)
                or not np.array_equal(self.field.ez_v_m, field.ez_v_m)):
            raise ValueError("轴向追踪的场段或电场不符")
        if (self.observation.planes != planes or self.backplate != boolean(backplate)
                or self.stop_key != _stop_key(planes, stop_on)):
            raise ValueError("轴向追踪的观测面或停止条件不符")


def _stop_key(planes, stop_on):
    if stop_on is None:
        return None
    plane, direction = stop_on
    direction = integer(direction)
    if direction not in (-1, 1):
        raise ValueError("停止面方向须取 -1 或 +1")
    return resolve_plane_index(planes, plane), direction


def _cross_time(z, target, velocity, acceleration):
    """First root on the monotone branch, and axial speed at that root."""
    dz = target - z
    kinetic = velocity**2
    work = 2*acceleration*dz
    discriminant = kinetic + work
    # Account for rounded coordinates, subtraction, and kinetic/work terms.
    bound = 8*float_info.epsilon*(kinetic + abs(work) + abs(acceleration)*(abs(z)+abs(target)))
    if discriminant < -bound:
        return inf, 0.
    speed = copysign(sqrt(discriminant) if work >= 0 or discriminant > bound else 0., dz)
    denominator = velocity + speed
    return (2*dz/denominator if denominator else inf), speed


def trace_axial(source, field, *, planes, stop_s, voltage_drives=None, backplate=False,
                stop_on=None):
    """Exact axial segments with ballistic transverse motion and exclusive birth-plane events.

    stop_s is an absolute experiment cutoff. An optional (plane, direction) pair
    stops each particle at its first matching crossing. Only the outer upper domain face
    can be declared a backplate. This reference has no 3D solid collision solver.
    """
    stop_s = real64(stop_s)
    if np.any(source.time_s > stop_s):
        raise ValueError("截止须有限且不早于出生")
    backplate = boolean(backplate)
    planes = tuple(planes)
    if any(p.normal != (0., 0., 1.) for p in planes):
        raise ValueError("轴向解析参考仅支持法向为 z 的观测面")
    stop_key = _stop_key(planes, stop_on)
    drives = tuple(voltage_drives or ())
    if len(drives) > len(field.edges_m) or any(not isinstance(d, (StaticDrive, PulseDrive)) for d in drives):
        raise ValueError("仅支持逐面静态或矩形脉冲驱动")
    edges = field.edges_m
    breaks = sorted({t for d in drives if isinstance(d, PulseDrive) for t in (d.start_s, d.stop_s)})
    q_m = source.species.charge_to_mass_c_kg

    def acceleration_at(zone, time_s):
        if zone + 1 >= len(drives):
            return field.ez_v_m[zone] * q_m
        voltage = drives[zone].voltage_v(time_s) - drives[zone+1].voltage_v(time_s)
        return voltage * (q_m / (edges[zone+1] - edges[zone]))

    rows, segments, terminals, turns = [], [], [], []
    reasons = []
    event_segments = []
    for pid, initial_t, initial_p, initial_v in zip(source.particle_id, source.time_s,
                                                   source.position_m, source.velocity_m_s):
        t, p, v = initial_t, initial_p.copy(), initial_v.copy()
        counts = {}
        zone = None
        reason = TerminalReason.DURATION
        while t < stop_s:
            if zone is None:
                zone = launch_zone(edges, p[2], v[2], lambda i: acceleration_at(i, t))
            if not 0 <= zone < len(edges)-1:
                reason = (TerminalReason.COLLISION if backplate and zone == len(edges)-1
                          else TerminalReason.DOMAIN_EXIT)
                break
            acceleration = acceleration_at(zone, t)
            end_drive = next((edge for edge in breaks if edge > t), inf)
            direction = int(np.sign(v[2] or acceleration))
            destination = zone + (direction > 0)
            edge = edges[destination]
            edge_dt, edge_speed = (_cross_time(p[2], edge, v[2], acceleration)
                                   if direction else (inf, 0.))
            turn_dt = -v[2]/acceleration if v[2]*acceleration < 0 else inf
            # A solid backplate wins over a turn. Grazing a transparent
            # interface leaves the particle in the incoming zone.
            touches_backplate = backplate and destination == len(edges)-1 and direction > 0
            grazing_edge = isfinite(edge_dt) and not edge_speed
            if grazing_edge:
                edge_dt = turn_dt
            deadline = min(end_drive, stop_s)
            deadline_dt = deadline - t
            physical_dt = min(edge_dt, turn_dt)
            # If a physical endpoint rounds to the represented deadline,
            # include it. Its state still uses the local flight duration.
            at_deadline = t + physical_dt == deadline
            dt = physical_dt if at_deadline else min(physical_dt, deadline_dt)
            at_edge = dt == edge_dt and (not grazing_edge or touches_backplate)
            at_turn = dt == turn_dt and not at_edge
            step_end = deadline if at_deadline or dt == deadline_dt else min(t + dt, deadline)
            if step_end <= t:
                raise ArithmeticError("实验时钟分辨率不足以区分连续事件")
            segment = Segment(int(pid), zone, t, step_end, tuple(p), tuple(v), acceleration)
            new_p, new_v = segment.state_after(dt)
            if at_edge or (at_turn and grazing_edge):
                new_p[2] = edge
            if at_edge:
                new_v[2] = edge_speed
            if at_turn:
                new_v[2] = 0.
            common = []
            for index, plane in enumerate(planes):
                if direction*(plane.z_m - p[2]) <= 0:
                    continue
                crossing_dt, axial_speed = _cross_time(p[2], plane.z_m, v[2], acceleration)
                in_window = crossing_dt <= dt or (
                    step_end == deadline and t + crossing_dt == deadline
                    and crossing_dt <= physical_dt
                )
                if not in_window or direction*axial_speed <= 0:
                    continue
                location, speed = segment.state_after(crossing_dt)
                location[2] = plane.z_m
                speed[2] = axial_speed
                if plane.in_aperture(location):
                    common.append((crossing_dt, index, location, speed))
            arrival_dt = inf
            for crossing_dt, index, location, speed in sorted(common, key=lambda row: row[:2]):
                if crossing_dt > arrival_dt:
                    break
                crossing_t = min(t + crossing_dt, step_end)
                key = (index, direction)
                counts[key] = counts.get(key, 0) + 1
                rows.append((pid, crossing_t, location, speed, index, direction, counts[key]))
                event_segments.append((len(segments), len(segments)))
                if key == stop_key:
                    step_end = crossing_t
                    new_p, new_v = location, speed
                    arrival_dt = crossing_dt
            segments.append(Segment(int(pid), zone, t, step_end, tuple(p), tuple(v), acceleration))
            t, p, v = step_end, new_p, new_v
            if isfinite(arrival_dt):
                reason = TerminalReason.OBSERVED
                break
            if at_turn:
                turns.append((int(pid), t, tuple(p), zone))
            if at_edge:
                zone += direction
                if not 0 <= zone < len(edges)-1:
                    reason = (TerminalReason.COLLISION if backplate and direction > 0
                              else TerminalReason.DOMAIN_EXIT)
                    break
            elif t == end_drive and v[2] == 0:
                # The new drive determines the launch direction after a wait.
                zone = None
        reasons.append(reason)
        terminals.append((int(pid), t, tuple(p), tuple(v), reason))
    columns = tuple(zip(*rows)) if rows else ((),)*7
    observation = Observation(planes, (-1, 1), True, *columns, tuple(reasons),
                              method="exact_piecewise_axial", source=source)
    return AxialTrace(observation, tuple(segments), tuple(turns), tuple(terminals), tuple(event_segments),
                      field=field, voltage_drives=drives, stop_s=stop_s, backplate=backplate, stop_key=stop_key)
