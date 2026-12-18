"""Positions at shared experiment times, including particles without a measured point."""

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from ..particles.release import ParticleRelease, ids
from ..physics.quantities import array64, immutable
from .motion import checked_tracks
from .terminal import TrackEnd, checked_ends


class SampleStatus(IntEnum):
    MISSING = 0
    PRESENT = 1
    NOT_BORN = 2
    LOST = 3


@dataclass(frozen=True, eq=False)
class PositionSnapshots:
    """One position per candidate time and ID. Ends, when supplied, follow the source."""

    source: ParticleRelease
    time_s: np.ndarray
    particle_ids: np.ndarray
    position_m: np.ndarray
    ends: tuple[TrackEnd, ...] | None = None
    status: np.ndarray = field(init=False, repr=False)
    parent_rows: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        t = array64(self.time_s)
        particles = ids(self.particle_ids)
        rows = self.source.rows_for(particles, coverage="complete")
        p = array64(self.position_m, allow_missing=True)
        if (t.ndim != 1 or not t.size or np.any(np.diff(t) <= 0)
                or p.shape != (len(t), len(rows), 3)):
            raise ValueError("快照须按递增的共同实验时刻与原母群排列")
        present = np.isfinite(p).all(axis=2)
        if np.any(~present & ~np.isnan(p).all(axis=2)):
            raise ValueError("未取得位置时须保留完整 NaN 三元组")
        status = np.full(present.shape, SampleStatus.MISSING, dtype=np.uint8)
        status[t[:, None] < self.source.time_s[rows]] = SampleStatus.NOT_BORN
        if self.ends is not None:
            ends = checked_ends(self.source, self.ends)
            object.__setattr__(self, "ends", ends)
            for column, row in enumerate(rows):
                end = ends[row]
                if end.stop_s is None:
                    continue
                after = np.searchsorted(t, end.stop_s, side="right")
                if present[after:, column].any():
                    raise ValueError("快照不能晚于本次追踪的停止时刻")
                if end.loss is not None:
                    status[after:, column] = SampleStatus.LOST
        if np.any(present & (status == SampleStatus.NOT_BORN)):
            raise ValueError("快照早于出生")
        status[present] = SampleStatus.PRESENT
        object.__setattr__(self, "time_s", immutable(t))
        object.__setattr__(self, "particle_ids", particles)
        object.__setattr__(self, "parent_rows", immutable(rows))
        object.__setattr__(self, "position_m", immutable(p))
        object.__setattr__(self, "status", immutable(status))

    def at_times(self, time_s):
        """Reuse only exact candidate instants. Never interpolate a missing column."""
        times = array64(time_s)
        if times.ndim != 1 or not times.size or np.any(np.diff(times) <= 0):
            raise ValueError("须指定严格递增的候选时刻")
        if np.array_equal(times, self.time_s):
            return self
        rows = np.searchsorted(self.time_s, times)
        if rows[-1] >= len(self.time_s) or not np.array_equal(self.time_s[rows], times):
            raise ValueError("预飞采样未覆盖指定的完整候选时刻")
        return PositionSnapshots(self.source, times, self.particle_ids, self.position_m[rows], self.ends)

    @classmethod
    def from_tracks(cls, source, tracks, time_s, *, max_gap_s=None):
        """Query only the requested instants. Never substitute a particle's last point."""
        tracks = checked_tracks(source, tracks)
        ends = tuple(track.end for track in tracks)
        times = array64(time_s)
        if times.ndim != 1:
            raise ValueError("快照须使用一列实验时刻")
        points = np.empty((len(times), len(tracks), 3))
        for column, track in enumerate(tracks):
            points[:, column] = track.positions_at(times, max_gap_s=max_gap_s)
        return cls(source, times, source.particle_id, points, ends)
