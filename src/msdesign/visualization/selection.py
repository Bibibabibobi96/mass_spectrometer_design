"""Bindings for the displayed subset. No global selection or implicit cross-run matching."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..particles.release import ids
from ..physics.quantities import array64, immutable, integer, real64
from ..tracing.snapshots import SampleStatus


def breaks(time_s, max_gap_s):
    """First row after each gap or same-time action. Never sort recorded samples."""
    gap = real64(max_gap_s)
    dt = np.diff(time_s)
    if gap <= 0 or np.any(dt < 0):
        raise ValueError("Expected ordered samples and a positive maximum gap")
    return 1+np.flatnonzero((dt > gap) | (dt == 0))


def segments(track, max_gap_s):
    edges = [0, *breaks(track.time_s, max_gap_s).tolist(), len(track.time_s)]
    return tuple(zip(edges, edges[1:]))


class Pick(NamedTuple):
    trial: str
    population: str
    particle_id: int
    sample: int | None
    time_s: float
    event: tuple[str, ...] | None


@dataclass(frozen=True, eq=False)
class ParticleRows:
    """Point order shared by both views. Paths are half-open row intervals, never joins."""
    trial: str
    population: str
    particle_id: np.ndarray
    position_m: np.ndarray
    time_s: np.ndarray
    sample: np.ndarray | None = None
    paths: tuple = ()
    event: tuple[str, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "particle_id", ids(self.particle_id))
        for key in ("position_m", "time_s"):
            object.__setattr__(self, key, immutable(array64(getattr(self, key))))
        if self.sample is not None:
            object.__setattr__(self, "sample", ids(self.sample))
        n = len(self.particle_id)
        if not self.trial.strip() or not self.population.strip() or (
                self.position_m.shape != (n, 3) or self.time_s.shape != (n,)
                or self.sample is not None and self.sample.shape != (n,)):
            raise ValueError("Each displayed particle row needs its trial, population and matching data")

    def pick(self, index):
        i = integer(index)
        if not 0 <= i < len(self.particle_id):
            raise IndexError(i)
        return Pick(self.trial, self.population, int(self.particle_id[i]),
                    None if self.sample is None else int(self.sample[i]), float(self.time_s[i]), self.event)

    def points(self, indices):
        """Gather or thin a point cloud. Preserve source ordinals, never draw shortcut lines."""
        i = ids(indices)
        if np.any(i < 0):
            raise IndexError("Point indices must be nonnegative")
        return ParticleRows(self.trial, self.population, self.particle_id[i], self.position_m[i],
                            self.time_s[i], None if self.sample is None else self.sample[i], event=self.event)

    def matching(self, pick, *, paired=False):
        """Whole particle, not a row number. Across trials require explicit pairing."""
        if pick.population != self.population or pick.trial != self.trial and not paired:
            raise ValueError("Different population or unpaired trials")
        return np.flatnonzero(self.particle_id == pick.particle_id)


def trajectories(trial, source, tracks, *, max_gap_s):
    """Use only the requested tracks. Keep the original population even for one selected ID."""
    tracks = tuple(tracks)
    keys = ids(t.particle_id for t in tracks)
    rows = source.rows_for(keys, coverage="subset")
    if not tracks or any(t.time_s[0] < birth for t, birth in zip(tracks, source.time_s[rows])):
        raise ValueError("Expected recorded motion at or after birth")
    paths = []
    sizes = [len(t.time_s) for t in tracks]
    offset = 0
    for t in tracks:
        paths.extend((offset+a, offset+b) for a, b in segments(t, max_gap_s) if b-a > 1)
        offset += len(t.time_s)
    return ParticleRows(trial, source.birth_digest, np.repeat(keys, sizes),
                        np.concatenate([t.position_m for t in tracks]), np.concatenate([t.time_s for t in tracks]),
                        np.concatenate([np.arange(n) for n in sizes]), tuple(paths))


def events(trial, source, *, event, particle_ids, position_m, time_s, ordinals):
    """Keep the original event ordinals, including repeated crossings of one surface."""
    keys, t = ids(particle_ids), array64(time_s)
    rows = source.rows_for(keys, coverage="events")
    if t.shape != rows.shape or np.any(t < source.time_s[rows]):
        raise ValueError("Event times must match particles and respect their births")
    if not isinstance(event, tuple) or not event or not all(isinstance(s, str) and s.strip() for s in event):
        raise ValueError("Identify the event and its scope")
    return ParticleRows(trial, source.birth_digest, keys, position_m, t, ids(ordinals), event=event)


def snapshot(trial, frames, time_s, *, particle_ids=None):
    """Only present samples at the exact experiment time. Missing columns stay in frames."""
    t = real64(time_s)
    i = np.searchsorted(frames.time_s, t)
    if i == len(frames.time_s) or frames.time_s[i] != t:
        raise ValueError("No recorded frame at the requested time")
    take = frames.status[i] == SampleStatus.PRESENT
    if particle_ids is not None:
        keys = ids(particle_ids)
        frames.source.rows_for(keys, coverage="subset")
        take &= np.isin(frames.particle_ids, keys)
    return ParticleRows(trial, frames.source.birth_digest, frames.particle_ids[take],
                        frames.position_m[i, take], np.full(np.count_nonzero(take), t))
