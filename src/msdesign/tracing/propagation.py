"""Shared recording rules for propagation. No field equations or numerical methods."""

import numpy as np

from ..geometry.shapes import ObservationPlane
from ..physics.quantities import integer, real64
from .observations import Observation, resolve_plane_index
from .terminal import ParticleStatus, StopReason, TrackEnd


def cutoffs(source, stop_s, duration_s):
    if (stop_s is None) == (duration_s is None):
        raise ValueError("须指定一个实验截止时刻或逐粒子持续时间")
    if stop_s is not None:
        stop_s = real64(stop_s)
        if np.any(source.time_s > stop_s):
            raise ValueError("实验截止时刻不能早于出生")
        return np.full_like(source.time_s, stop_s)
    duration_s = real64(duration_s)
    if duration_s <= 0:
        raise ValueError("持续时间须为有限正值")
    stop = source.time_s + duration_s
    if not np.isfinite(stop).all() or np.any(stop <= source.time_s):
        raise ArithmeticError("实验时钟无法表示这段飞行时间")
    return stop


def stop_key(planes, stop_on):
    if stop_on is None:
        return None
    plane, direction, *count = stop_on
    direction = integer(direction)
    if direction not in (-1, 1):
        raise ValueError("停止面方向须取 -1 或 +1")
    if len(count) > 1 or (count and integer(count[0]) <= 0):
        raise ValueError("停止穿面序号须为正整数")
    return resolve_plane_index(planes, plane), direction, count[0] if count else 1


class Crossings:
    """One local recorder per calculation. Only valid crossings can request a stop."""

    def __init__(self, planes, stop_on):
        self.planes = tuple(planes)
        if (any(type(p) is not ObservationPlane for p in self.planes)
                or len({p.key for p in self.planes}) != len(self.planes)):
            raise ValueError("观测面须按实例和面名唯一")
        self.stop_key = stop_key(self.planes, stop_on)
        self.rows = []
        self.ends = []
        self.counts = {}

    def record(self, pid, start_s, candidates):
        stop = None
        for dt, index, point, velocity in sorted(candidates, key=lambda row: row[:2]):
            if stop is not None and dt > stop[0]:
                break
            plane = self.planes[index]
            sign = int(np.sign(velocity @ plane.normal))
            if not sign or not plane.in_aperture(point):
                continue
            time_s = start_s + dt
            if time_s <= start_s:
                raise ArithmeticError("实验时钟分辨率不足以区分穿面")
            key = index, sign
            n = self.counts[key] = self.counts.get(key, 0) + 1
            self.rows.append((pid, time_s, point, velocity, index, sign, n))
            if (index, sign, n) == self.stop_key:
                stop = dt, point, velocity
        return stop

    def finish(self, pid, reason, time_s, point, velocity, *, loss=None, boundary=None):
        active = reason in (StopReason.DURATION, StopReason.PLANE)
        self.ends.append(TrackEnd.at_state(pid, reason, time_s, point, velocity, loss=loss,
                                           status=ParticleStatus.ACTIVE if active else ParticleStatus.STOPPED,
                                           boundary=boundary))
        self.counts.clear()

    def observation(self, source, method):
        return Observation.from_crossings(source, self.planes, self.rows, self.ends, method=method)
