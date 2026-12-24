"""Persist realized sampled motion, preserving the two sides of an instantaneous interaction."""

from typing import NamedTuple

import numpy as np

from ...physics.quantities import immutable, integers64, real64
from ...tracing.motion import MotionOrigin, SampledTrack, checked_tracks
from ...tracing.terminal import checked_ends
from .tables import MOTION_ROWS, motion_binding, read_particle_table, vector_column, vectors, write_particle_table


def _batches(tracks):
    """Pack short tracks together. Split a long track without sorting coincident samples."""
    import pyarrow as pa

    pending = []
    count = 0
    for track in sorted(tracks, key=lambda x: x.particle_id):
        n = len(track.time_s)
        if count and count + n > MOTION_ROWS:
            yield pa.concat_tables(pending)
            pending, count = [], 0
        for start in range(0, n, MOTION_ROWS):
            rows = slice(start, start+MOTION_ROWS)
            times = track.time_s[rows]
            data = dict(particle_id=np.full(len(times), track.particle_id, dtype=np.int64),
                        sample=np.arange(start, start+len(times), dtype=np.int64), time_s=times)
            for name in ("position_m", "velocity_m_s"):
                data[name] = vector_column(pa, getattr(track, name)[rows])
            batch = pa.table(data)
            if n > MOTION_ROWS:
                yield batch
            else:
                pending.append(batch)
                count += n
    if pending:
        yield pa.concat_tables(pending)


def write_tracks(path, source, tracks, *, frame, basis):
    tracks = checked_tracks(source, tracks)
    if not tracks:
        raise ValueError("Cannot save empty population trajectories")
    binding = motion_binding(source, (t.end for t in tracks), frame, basis)
    write_particle_table(path, _batches(tracks), "tracks", version=2, trial=tracks[0].origin.trial, **binding)


class TrackSamples(NamedTuple):
    """A projection of original rows. No assertion of full coverage or physical termination."""
    origin: MotionOrigin
    particle_id: int
    rows: np.ndarray
    time_s: np.ndarray
    position_m: np.ndarray | None
    velocity_m_s: np.ndarray | None


def _parts(table, wanted):
    keys = table["particle_id"].to_numpy()
    if np.any(keys[1:] < keys[:-1]):
        raise ValueError("Trajectory particle order mismatch")
    lo, hi = np.searchsorted(keys, wanted), np.searchsorted(keys, wanted, side="right")
    if np.sum(hi-lo) != len(keys):
        raise ValueError("Extra trajectory particles")
    for a, b in zip(lo, hi):
        yield table.slice(a, b-a)


def read_track_samples(path, source, *, frame, basis, ends, particle_id, window_s, quantities):
    """Read one closed event, phase or time window. Preserve both sides of any jump."""
    return read_track_windows(path, source, frame=frame, basis=basis, ends=ends,
                              particle_ids=[particle_id], window_s=window_s, quantities=quantities)[0]


def read_track_windows(path, source, *, frame, basis, ends, particle_ids, window_s, quantities):
    """Project a common closed window once. Return one slice per selected ID, including empty slices."""
    start, stop = map(real64, window_s)
    if start > stop or quantities not in ("position", "velocity", "state"):
        raise ValueError("Specify an ordered interval and position, velocity or state")
    wanted = integers64(particle_ids)
    if not len(source.rows_for(wanted, coverage="subset")):
        raise ValueError("Specify at least one track")
    binding = motion_binding(source, checked_ends(source, ends), frame, basis)
    columns = ["particle_id", "sample", "time_s"]
    if quantities != "velocity":
        columns.append("position_m")
    if quantities != "position":
        columns.append("velocity_m_s")
    data, meta = read_particle_table(path, "tracks", version=2, columns=columns, expected=binding,
                                     select=("particle_id", np.sort(wanted)), window_s=(start, stop))
    origin = MotionOrigin(source, meta["trial"])
    result = []
    for pid, part in zip(wanted, _parts(data, wanted), strict=True):
        rows, times = part["sample"].to_numpy(), part["time_s"].to_numpy()
        if np.any(np.diff(rows) != 1) or np.any(np.diff(times) < 0):
            raise ValueError("Missing or reordered samples in recorded window")
        p, v = (immutable(vectors(part[k])) if k in columns else None for k in ("position_m", "velocity_m_s"))
        result.append(TrackSamples(origin, int(pid), immutable(rows), immutable(times), p, v))
    return tuple(result)


def read_tracks(path, source, *, frame, basis, ends, particle_ids=None):
    """Return whole tracks in request order. Keep the original birth and terminal tables separate."""
    ends = checked_ends(source, ends)
    wanted = source.particle_id if particle_ids is None else integers64(particle_ids)
    rows = source.rows_for(wanted, coverage="subset")
    if not len(rows):
        raise ValueError("Specify at least one track")
    select = None if particle_ids is None else ("particle_id", np.sort(wanted))
    binding = motion_binding(source, ends, frame, basis)
    table, metadata = read_particle_table(path, "tracks", version=2, select=select, expected=binding)
    result = []
    origin = MotionOrigin(source, metadata["trial"])
    for part, row in zip(_parts(table, wanted), rows, strict=True):
        if not len(part) or not np.array_equal(part["sample"].to_numpy(), np.arange(len(part))):
            raise ValueError("Missing track or reordered particle samples")
        p, v = vectors(part["position_m"]), vectors(part["velocity_m_s"])
        result.append(SampledTrack(part["time_s"].to_numpy(), p, v, ends[row], origin=origin))
    return checked_tracks(source, result, subset=True)
