"""Event-driven reference for spatially and temporally piecewise constant Ez."""

from dataclasses import dataclass
from math import inf, isfinite, sqrt

import numpy as np

from ..fields.drive import PulseDrive, StaticDrive
from .observations import Observation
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
        dt = time_s - self.start_s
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


def _cross_time(dz, velocity, acceleration):
    """First reachable root on the monotone branch, including a turning endpoint."""
    discriminant = velocity**2 + 2*acceleration*dz
    if discriminant < 0:
        return inf
    denominator = velocity + np.copysign(sqrt(discriminant), dz)
    return 2*dz/denominator if denominator else inf


def trace_axial(source, field, *, planes, stop_s, voltage_drives=None, backplate=False,
                detector_terminal=False):
    """Exact axial segments with ballistic transverse motion and exclusive birth-plane events.

    stop_s is an absolute experiment cutoff. Only the outer upper domain face
    can be declared a backplate. This reference has no 3D solid collision solver.
    """
    if not isfinite(stop_s) or np.any(source.time_s > stop_s):
        raise ValueError("截止须有限且不早于出生")
    planes = tuple(planes)
    if any(p.axis != "z" for p in planes):
        raise ValueError("轴向解析参考仅支持法向为 z 的观测面")
    drives = tuple(voltage_drives or ())
    if len(drives) > len(field.edges_m) or any(not isinstance(d, (StaticDrive, PulseDrive)) for d in drives):
        raise ValueError("仅支持逐面静态或矩形脉冲驱动")
    edges = field.edges_m
    breaks = sorted({t for d in drives if isinstance(d, PulseDrive) for t in (d.start_s, d.stop_s)})
    q_m = source.species.charge_to_mass_c_kg
    rows, segments, terminals, turns = [], [], [], []
    reasons = []
    event_segments = []
    for pid, initial_t, initial_p, initial_v in zip(source.particle_id, source.time_s,
                                                   source.position_m, source.velocity_m_s):
        t, p, v = initial_t, initial_p.copy(), initial_v.copy()
        counts = {}
        zone = int(np.searchsorted(edges, p[2], side="right" if v[2] >= 0 else "left")-1)
        reason = TerminalReason.DURATION
        while t < stop_s:
            if not 0 <= zone < len(edges)-1:
                reason = (TerminalReason.COLLISION if backplate and zone == len(edges)-1
                          else TerminalReason.DOMAIN_EXIT)
                break
            acceleration = field.ez_v_m[zone]*q_m
            if zone+1 < len(drives):
                acceleration = (float(drives[zone].voltage_v(t)) - float(drives[zone+1].voltage_v(t)))
                acceleration *= q_m/(edges[zone+1]-edges[zone])
            end_drive = next((edge for edge in breaks if edge > t), inf)
            direction = int(np.sign(v[2] or acceleration))
            destination = zone + (direction > 0)
            edge = edges[destination]
            if direction and p[2] == edge:
                zone += direction
                continue
            edge_dt = _cross_time(edge-p[2], v[2], acceleration) if direction else inf
            turn_dt = -v[2]/acceleration if v[2]*acceleration < 0 else inf
            physical_dt, next_t = min(edge_dt, turn_dt), min(end_drive, stop_s)
            # Absolute clock comparisons ensure a reported event never falls beyond cutoff.
            step_end = min(t + physical_dt, next_t)
            at_turn = step_end == t + turn_dt
            at_edge = step_end == t + edge_dt and not at_turn
            if step_end <= t:
                raise ArithmeticError("实验时钟分辨率不足以区分连续事件")
            segment = Segment(int(pid), zone, t, step_end, tuple(p), tuple(v), acceleration)
            new_p, new_v = segment.state(step_end)
            if at_edge:
                new_p[2] = edge
            if at_turn:
                new_v[2] = 0.
            common = []
            for index, plane in enumerate(planes):
                dz = plane.z_m - p[2]
                if direction*dz <= 0 or direction*(new_p[2]-plane.z_m) < 0:
                    continue
                if at_turn and plane.z_m == new_p[2]:
                    continue
                crossing_t = min(t + _cross_time(dz, v[2], acceleration), step_end)
                location, speed = segment.state(crossing_t)
                location[2] = plane.z_m
                if direction*speed[2] > 0 and plane.contains(location):
                    common.append((crossing_t, index, location, speed))
            arrived = False
            for crossing_t, index, location, speed in sorted(common, key=lambda row: row[:2]):
                key = (index, direction)
                counts[key] = counts.get(key, 0) + 1
                rows.append((pid, crossing_t, location, speed, index, direction, counts[key]))
                event_segments.append((len(segments), len(segments)))
                if detector_terminal and direction < 0 and planes[index].name == "detector":
                    step_end = crossing_t
                    new_p, new_v = location, speed
                    arrived = True
                    break
            segments.append(Segment(int(pid), zone, t, step_end, tuple(p), tuple(v), acceleration))
            t, p, v = step_end, new_p, new_v
            if arrived:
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
        reasons.append(reason)
        terminals.append((int(pid), t, tuple(p), tuple(v), reason))
    columns = tuple(zip(*rows)) if rows else ((),)*7
    complete = TerminalReason.DURATION not in reasons
    observation = Observation(planes, (-1, 1), complete, *columns, tuple(reasons),
                              method="exact_piecewise_axial")
    return AxialTrace(observation, tuple(segments), tuple(turns), tuple(terminals), tuple(event_segments))
