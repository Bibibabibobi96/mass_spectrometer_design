"""Positions and optional velocities at shared experiment times, including particles without a measured point."""

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from ..particles.release import ParticleRelease
from ..physics.quantities import array64, immutable, integers64
from .motion import MotionOrigin, checked_tracks
from .terminal import ParticleStatus, StopReason, TrackEnd, checked_ends


class SampleStatus(IntEnum):
    MISSING = 0
    PRESENT = 1
    NOT_BORN = 2
    LOST = 3
    STOPPED = 4
    NOT_COMPUTED = 5
    UNKNOWN = 6


def _after_stop(end):
    if end.loss is not None:
        return SampleStatus.LOST
    if (end.status in (ParticleStatus.STOPPED, ParticleStatus.FROZEN, ParticleStatus.STUCK, ParticleStatus.DISAPPEARED)
            or end.reason in (StopReason.CONTACT, StopReason.STATIONARY, StopReason.REACTION, StopReason.APERTURE)):
        return SampleStatus.STOPPED
    if end.reason in (StopReason.DURATION, StopReason.PLANE, StopReason.DOMAIN_EXIT):
        return SampleStatus.NOT_COMPUTED
    return SampleStatus.UNKNOWN


@dataclass(frozen=True, eq=False)
class Snapshots:
    """One position per candidate time and ID. Ends, when supplied, follow the source."""

    source: ParticleRelease
    time_s: np.ndarray
    particle_ids: np.ndarray
    position_m: np.ndarray
    ends: tuple[TrackEnd, ...] | None = None
    velocity_m_s: np.ndarray | None = field(default=None, kw_only=True)
    velocity_side: str | None = field(default=None, kw_only=True)
    origin: MotionOrigin | None = field(default=None, kw_only=True, repr=False)
    evaluation: str = field(default="recorded", kw_only=True)
    interpolated: np.ndarray | None = field(default=None, kw_only=True, repr=False)
    status: np.ndarray = field(init=False, repr=False)
    parent_rows: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if self.origin is not None:
            self.source.require_same_births(self.origin.source)
        t = array64(self.time_s)
        particles = integers64(self.particle_ids)
        rows = self.source.rows_for(particles, coverage="complete")
        p = array64(self.position_m, allow_missing=True)
        if (t.ndim != 1 or not t.size or np.any(np.diff(t) <= 0)
                or p.shape != (len(t), len(rows), 3)):
            raise ValueError("Align snapshots to increasing common times and original population")
        present = np.isfinite(p).all(axis=2)
        if self.evaluation not in ("recorded", "analytic", "dense"):
            raise ValueError("Specify snapshot evaluation method")
        if self.interpolated is not None:
            mask = np.asarray(self.interpolated)
            if (self.evaluation != "recorded" or mask.dtype.kind != "b"
                    or mask.shape != present.shape or np.any(mask & ~present)):
                raise ValueError("Mark only interpolated positions between discrete samples")
            object.__setattr__(self, "interpolated", immutable(mask.astype(np.uint8)).view(bool))
        if np.any(~present & ~np.isnan(p).all(axis=2)):
            raise ValueError("Missing position requires full NaN triple")
        if self.velocity_m_s is not None:
            v = array64(self.velocity_m_s, allow_missing=True)
            if (self.velocity_side not in ("before", "after", "recorded") or v.shape != p.shape
                    or not np.array_equal(np.isnan(v), np.isnan(p))):
                raise ValueError("Specify velocity side and align with positions by time and particle")
            object.__setattr__(self, "velocity_m_s", immutable(v))
        elif self.velocity_side is not None:
            raise ValueError("Missing velocity")
        status = np.full(present.shape, SampleStatus.MISSING, dtype=np.uint8)
        status[t[:, None] < self.source.time_s[rows]] = SampleStatus.NOT_BORN
        if self.ends is not None:
            ends = checked_ends(self.source, self.ends)
            object.__setattr__(self, "ends", ends)
            for column, row in enumerate(rows):
                end = ends[row]
                if end.stop_s is None:
                    if end.last is not None and end.reason in (StopReason.UNKNOWN, StopReason.SOLVER_FAILURE):
                        status[t > end.last.time_s, column] = SampleStatus.UNKNOWN
                    continue
                after = np.searchsorted(t, end.stop_s, side="right")
                if present[after:, column].any():
                    raise ValueError("Snapshot after tracking stop")
                status[after:, column] = _after_stop(end)
        if np.any(present & (status == SampleStatus.NOT_BORN)):
            raise ValueError("Snapshot before birth")
        status[present] = SampleStatus.PRESENT
        object.__setattr__(self, "time_s", immutable(t))
        object.__setattr__(self, "particle_ids", particles)
        object.__setattr__(self, "parent_rows", immutable(rows))
        object.__setattr__(self, "position_m", immutable(p))
        object.__setattr__(self, "status", immutable(status))

    @property
    def unresolved(self):
        """Only known absence or an actual position resolves population membership."""
        return ~np.isin(self.status, (SampleStatus.PRESENT, SampleStatus.NOT_BORN, SampleStatus.LOST))

    def time_rows(self, time_s):
        """Locate exact recorded instants without copying the population or interpolating."""
        times = array64(time_s)
        if times.ndim != 1 or not times.size or np.any(np.diff(times) <= 0):
            raise ValueError("Specify strictly increasing candidate times")
        rows = np.searchsorted(self.time_s, times)
        if rows[-1] >= len(self.time_s) or not np.array_equal(self.time_s[rows], times):
            raise ValueError("No recorded frame at a requested candidate time")
        return rows

    def at_times(self, time_s):
        """Reuse only exact candidate instants. Never interpolate a missing column."""
        times = array64(time_s)
        if np.array_equal(times, self.time_s):
            return self
        rows = self.time_rows(times)
        velocity = None if self.velocity_m_s is None else self.velocity_m_s[rows]
        return Snapshots(self.source, times, self.particle_ids, self.position_m[rows], self.ends,
                         evaluation=self.evaluation,
                         interpolated=None if self.interpolated is None else self.interpolated[rows],
                         velocity_m_s=velocity, velocity_side=self.velocity_side, origin=self.origin)

    @classmethod
    def from_motion(cls, result, time_s, *, velocity_side=None, max_gap_s=None):
        """Ask the original result for states on the experiment clock. Never run a solver."""
        if isinstance(result, cls):
            if max_gap_s is not None or velocity_side not in (None, result.velocity_side):
                raise ValueError("Stored snapshots require exact samples on original side")
            return result.at_times(time_s)
        if hasattr(result, "snapshots_at"):
            return result.snapshots_at(time_s, velocity_side=velocity_side, max_gap_s=max_gap_s)
        if getattr(result, "tracks", None) is None:
            raise ValueError("No track to sample, cannot infer motion from final state")
        return cls.from_tracks(result.source, result.tracks, time_s,
                               max_gap_s=max_gap_s, velocity_side=velocity_side)

    @classmethod
    def from_tracks(cls, source, tracks, time_s, *, max_gap_s=None, velocity_side=None):
        """Query only the requested instants. Never substitute a particle's last point."""
        tracks = checked_tracks(source, tracks)
        ends = tuple(track.end for track in tracks)
        times = array64(time_s)
        if times.ndim != 1:
            raise ValueError("Specify one column of experiment times")
        points = np.empty((len(times), len(tracks), 3))
        interpolated = None if max_gap_s is None else np.zeros(points.shape[:2], dtype=bool)
        velocity = None if velocity_side is None else np.empty_like(points)
        for column, track in enumerate(tracks):
            if velocity is None:
                points[:, column] = track.positions_at(times, max_gap_s=max_gap_s)
            else:
                points[:, column], velocity[:, column] = track.states_at(
                    times, side=velocity_side, max_gap_s=max_gap_s)
            if interpolated is not None:
                interpolated[:, column] = np.isfinite(points[:, column, 0]) & ~np.isin(times, track.time_s)
        return cls(source, times, source.particle_id, points, ends, origin=tracks[0].origin if tracks else None,
                   velocity_m_s=velocity, velocity_side=velocity_side, interpolated=interpolated)
