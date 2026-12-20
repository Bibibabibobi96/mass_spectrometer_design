"""Shared recording rules for propagation. No field equations or numerical methods."""

import numpy as np

from ...physics.quantities import array64, integer, real64
from ..observations import Observation, recording_planes, resolve_plane_index
from ..snapshots import Snapshots
from ..terminal import ParticleStatus, StopReason, TrackEnd


def segment_snapshots(observation, segments, time_s, velocity_side, max_gap_s, evaluation):
    """Evaluate only accepted intervals. Shared endpoints belong to the requested side."""
    if max_gap_s is not None:
        raise ValueError("Analytical segments and dense solutions do not accept interpolation intervals")
    times = array64(time_s)
    if times.ndim != 1 or not times.size or np.any(np.diff(times) <= 0):
        raise ValueError("Specify strictly increasing experiment times")
    if velocity_side not in (None, "before", "after"):
        raise ValueError("Select before or after")
    source, ends = observation.source, observation.ends
    columns = {int(pid): i for i, pid in enumerate(source.particle_id)}
    points = np.full((len(times), len(columns), 3), np.nan)
    velocity = None if velocity_side is None else np.full_like(points, np.nan)
    for segment in segments:
        col = columns[segment.particle_id]
        a = np.searchsorted(times, segment.start_s)
        b = np.searchsorted(times, segment.end_s, side="right")
        if a < b and velocity_side != "after" and np.isfinite(points[a, col, 0]):
            a += 1
        if a < b:
            p, v = segment._states(times[a:b])
            points[a:b, col] = p
            if velocity is not None:
                velocity[a:b, col] = v
    # Include immediate stops and the outgoing side of a final instantaneous jump.
    for i, end in enumerate(ends):
        row = np.searchsorted(times, end.last.time_s)
        if row < len(times) and times[row] == end.last.time_s:
            points[row, i] = end.last.position_m
            if velocity is not None and (velocity_side == "after" or np.isnan(velocity[row, i, 0])):
                velocity[row, i] = end.last.velocity_m_s
    return Snapshots(source, times, source.particle_id, points, ends, origin=observation.origin,
                     velocity_m_s=velocity, velocity_side=velocity_side, evaluation=evaluation)


def cutoffs(source, stop_s, duration_s):
    if (stop_s is None) == (duration_s is None):
        raise ValueError("Specify experiment cutoff or per-particle duration")
    if stop_s is not None:
        stop_s = real64(stop_s)
        if np.any(source.time_s > stop_s):
            raise ValueError("Cutoff before birth")
        return np.full_like(source.time_s, stop_s)
    duration_s = real64(duration_s)
    if duration_s <= 0:
        raise ValueError("Duration must be finite and positive")
    stop = source.time_s + duration_s
    if not np.isfinite(stop).all() or np.any(stop <= source.time_s):
        raise ArithmeticError("Clock cannot represent flight duration")
    return stop


def stop_key(planes, stop_on):
    if stop_on is None:
        return None
    plane, direction, *count = stop_on
    direction = integer(direction)
    if direction not in (-1, 1):
        raise ValueError("Stop plane direction must be -1 or +1")
    if len(count) > 1 or (count and integer(count[0]) <= 0):
        raise ValueError("Stop crossing must be positive integer")
    return resolve_plane_index(planes, plane), direction, count[0] if count else 1


class Crossings:
    """One local recorder per calculation. Only valid crossings can request a stop."""

    def __init__(self, planes, stop_on):
        self.planes = recording_planes(planes)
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
                raise ArithmeticError("Clock cannot resolve crossings")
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

    def observation(self, source, method, *, origin=None):
        return Observation.from_crossings(source, self.planes, self.rows, self.ends, method=method, origin=origin)
