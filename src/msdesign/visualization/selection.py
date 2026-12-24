"""Bindings for the displayed subset. No global selection or implicit cross-run matching."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, boolean, immutable, integer, integers64
from ..tracing.motion import checked_tracks
from ..tracing.snapshots import SampleStatus


class Pick(NamedTuple):
    trial: str
    population: str
    particle_id: int
    sample: int | None
    time_s: float
    event: tuple[str, ...] | None
    evaluation: str | None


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
    evaluation: str | None = None
    interpolated: np.ndarray | None = None

    def __post_init__(self):
        object.__setattr__(self, "particle_id", integers64(self.particle_id))
        for key in ("position_m", "time_s"):
            object.__setattr__(self, key, immutable(array64(getattr(self, key))))
        if self.sample is not None:
            object.__setattr__(self, "sample", integers64(self.sample))
        n = len(self.particle_id)
        if self.interpolated is not None:
            mask = np.asarray(self.interpolated)
            if mask.dtype.kind != "b" or mask.shape != (n,) or self.evaluation != "recorded":
                raise ValueError("Only recorded frames carry a per-row interpolation mask")
            object.__setattr__(self, "interpolated", immutable(mask.view(np.uint8)).view(bool))
        if not self.trial.strip() or not self.population.strip() or (
                self.position_m.shape != (n, 3) or self.time_s.shape != (n,)
                or self.sample is not None and self.sample.shape != (n,)):
            raise ValueError("Each displayed particle row needs its trial, population and matching data")

    @property
    def isolated(self):
        """Rows outside any line, in the same order in every point renderer."""
        mask = np.ones(len(self.time_s), dtype=bool)
        for a, b in self.paths:
            mask[a:b] = False
        return np.flatnonzero(mask)

    def pick(self, index):
        i = integer(index)
        if not 0 <= i < len(self.particle_id):
            raise IndexError(i)
        interpolated = self.interpolated is not None and self.interpolated[i]
        return Pick(self.trial, self.population, int(self.particle_id[i]),
                    None if self.sample is None else int(self.sample[i]), float(self.time_s[i]), self.event,
                    "interpolated" if interpolated else self.evaluation)

    def points(self, indices):
        """Gather or thin a point cloud. Preserve source ordinals, never draw shortcut lines."""
        i = integers64(indices)
        if np.any(i < 0):
            raise IndexError("Point indices must be nonnegative")
        return ParticleRows(self.trial, self.population, self.particle_id[i], self.position_m[i],
                            self.time_s[i], None if self.sample is None else self.sample[i], event=self.event,
                            evaluation=self.evaluation,
                            interpolated=None if self.interpolated is None else self.interpolated[i])

    def matching(self, pick, *, paired=False):
        """Whole particle, not a row number. Across trials require explicit pairing."""
        paired = boolean(paired)
        if pick.population != self.population or pick.trial != self.trial and not paired:
            raise ValueError("Different population or unpaired trials")
        return np.flatnonzero(self.particle_id == pick.particle_id)


def trajectories(tracks, *, max_gap_s, point_stride=None):
    """Full paths or sampled points retaining the endpoints of every continuous interval."""
    tracks = tuple(tracks)
    if not tracks or tracks[0].origin is None or tracks[0].origin.trial is None:
        raise ValueError("Expected trial and birth population bound by the motion producer")
    origin = tracks[0].origin
    checked_tracks(origin.source, tracks, subset=True)
    keys = integers64(t.particle_id for t in tracks)
    stride = 1 if point_stride is None else integer(point_stride)
    if stride < 1:
        raise ValueError("Expected a positive point stride")
    paths, times, positions, samples = [], [], [], []
    offset = 0
    for t in tracks:
        parts = t.segments(max_gap_s)
        if point_stride is None or not parts:
            paths.extend((offset+a, offset+b) for a, b in parts if b-a > 1)
            samples.append(np.arange(len(t.time_s)))
            times.append(t.time_s)
            positions.append(t.position_m)
        else:
            take = np.concatenate([np.r_[a:b-1:stride, b-1] for a, b in parts])
            samples.append(take)
            times.append(t.time_s[take])
            positions.append(t.position_m[take])
        offset += len(t.time_s)
    return ParticleRows(origin.trial, origin.source.birth_digest, np.repeat(keys, list(map(len, times))),
                        np.concatenate(positions), np.concatenate(times), np.concatenate(samples), tuple(paths))


def events(origin, *, event, particle_ids, position_m, time_s, ordinals):
    """Keep the original event ordinals, including repeated crossings of one surface."""
    keys, t = integers64(particle_ids), array64(time_s)
    if origin is None or origin.trial is None:
        raise ValueError("Expected trial and birth population bound by the event producer")
    rows = origin.source.rows_for(keys, coverage="events")
    if t.shape != rows.shape or np.any(t < origin.source.time_s[rows]):
        raise ValueError("Event times must match particles and respect their births")
    if not isinstance(event, tuple) or not event or not all(isinstance(s, str) and s.strip() for s in event):
        raise ValueError("Identify the event and its scope")
    return ParticleRows(origin.trial, origin.source.birth_digest, keys, position_m, t, integers64(ordinals), event=event)


def crossings(observation, *, plane, direction, crossing=None):
    """Select existing directed visits using their recorded surface, direction and visit number."""
    (index, sign, _), rows = observation.crossing_rows(plane=plane, direction=direction, crossing=crossing)
    event = ("crossing", *observation.planes[index].key, str(sign))
    return events(observation.origin, event=event, particle_ids=observation.particle_id[rows],
                  position_m=observation.position_m[rows], time_s=observation.time_s[rows],
                  ordinals=observation.crossing[rows])


def frame_summary(frames, time_s):
    """Include particles that have no drawable position, even on a completely empty frame."""
    i, = frames.time_rows([time_s])
    counts = np.bincount(frames.status[i], minlength=len(SampleStatus))
    return " · ".join(f"{s.name.replace('_', ' ').capitalize()} {counts[s]}" for s in SampleStatus if counts[s])


def snapshot(frames, time_s, *, particle_ids=None):
    """Only present samples at the exact experiment time. Missing columns stay in frames."""
    if frames.origin is None or frames.origin.trial is None:
        raise ValueError("Expected a trial bound by the frame producer")
    i, = frames.time_rows([time_s])
    take = frames.status[i] == SampleStatus.PRESENT
    if particle_ids is not None:
        keys = integers64(particle_ids)
        frames.source.rows_for(keys, coverage="subset")
        take &= np.isin(frames.particle_ids, keys)
    return ParticleRows(frames.origin.trial, frames.source.birth_digest, frames.particle_ids[take],
                        frames.position_m[i, take], np.full(np.count_nonzero(take), frames.time_s[i]),
                        evaluation=frames.evaluation,
                        interpolated=None if frames.interpolated is None else frames.interpolated[i, take])
