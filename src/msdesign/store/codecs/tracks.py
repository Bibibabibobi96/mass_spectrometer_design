"""Persist realized sampled motion, preserving the two sides of an instantaneous interaction."""

import numpy as np

from ...particles.release import ids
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


def read_tracks(path, source, *, frame, basis, ends, particle_ids=None):
    """Return whole tracks in request order. Keep the original birth and terminal tables separate."""
    ends = checked_ends(source, ends)
    wanted = source.particle_id if particle_ids is None else ids(particle_ids)
    rows = source.rows_for(wanted, coverage="subset")
    if not len(rows):
        raise ValueError("Specify at least one track")
    select = None if particle_ids is None else ("particle_id", np.sort(wanted))
    binding = motion_binding(source, ends, frame, basis)
    table, metadata = read_particle_table(path, "tracks", version=2, select=select, expected=binding)
    keys = table["particle_id"].to_numpy()
    if np.any(keys[1:] < keys[:-1]):
        raise ValueError("Trajectory particle order mismatch")
    result = []
    origin = MotionOrigin(source, metadata["trial"])
    for pid, row in zip(wanted, rows, strict=True):
        a, b = np.searchsorted(keys, pid), np.searchsorted(keys, pid, side="right")
        part = table.slice(a, b-a)
        if a == b or not np.array_equal(part["sample"].to_numpy(), np.arange(b-a)):
            raise ValueError("Missing track or reordered particle samples")
        p, v = vectors(part["position_m"]), vectors(part["velocity_m_s"])
        result.append(SampledTrack(part["time_s"].to_numpy(), p, v, ends[row], origin=origin))
    if sum(len(t.time_s) for t in result) != len(keys):
        raise ValueError("Extra trajectory particles")
    return checked_tracks(source, result, subset=True)
