"""Independent contact checks on straight flights or sampled tracks."""

from typing import NamedTuple

import numpy as np

from ..geometry.electrodes import members
from ..geometry.material import occupies, segment_entry, supporting_faces
from ..physics.quantities import gap_exceeded, real64


class ChordEntry(NamedTuple):
    particle_id: int
    bracket_s: tuple[float, float]
    time_s: float
    position_m: tuple[float, float, float]
    surface: tuple[str, str]


def ballistic_entries(source, geometry, duration_s):
    """First material entry on each unforced ray. Times are elapsed since release."""
    duration = real64(duration_s)
    if duration <= 0:
        raise ValueError("Positive flight time required")
    solids = [(name, e.body, tuple(supporting_faces(e.body))) for name, e in members(geometry)]
    result = []
    for p, v in zip(source.position_m, source.velocity_m_s, strict=True):
        hits = []
        for name, body, faces in solids:
            if occupies(body, p, v):
                raise ValueError("Birth inside material or directed inward from surface")
            hit = segment_entry(body, faces, p, v*duration)
            if hit:
                u, _, point = hit
                hits.append((u*duration, (name, body.name), point))
        hits.sort()
        if len(hits) > 1 and hits[1][0]-hits[0][0] <= 64*np.finfo(float).eps*duration:
            raise ValueError("Ambiguous simultaneous first entry into multiple solids")
        result.append(hits[0] if hits else None)
    return tuple(result)


def interior_samples(track, geometry, *, contains=None):
    """Strictly interior recorded rows by installed solid. No interpolation or stop edits."""
    rows = {}
    for instance, electrode in members(geometry):
        body = electrode.body
        key = instance, body.name
        mask = np.asarray(body.contains(track.position_m) if contains is None
                          else contains(key, track.position_m))
        if mask.dtype != bool or mask.shape != track.time_s.shape:
            raise ValueError("Require one membership decision per recorded position")
        indices = np.flatnonzero(mask)
        if indices.size:
            indices.setflags(write=False)
            rows[key] = indices
    return rows


def first_interior_sample(rows):
    """Reduce interior_samples once, retaining every installed solid at the earliest row."""
    if not rows:
        return None
    first = min(indices[0] for indices in rows.values())
    return int(first), frozenset(key for key, indices in rows.items() if indices[0] == first)


def first_chord_entry(track, body, *, max_gap_s):
    """First chord crossing, never a proof of contact or clearance of a curved path."""
    if not track.end.complete:
        raise ValueError("First entry estimate requires complete record")
    points, t = track.position_m, track.time_s
    if np.any(gap_exceeded(t[:-1], t[1:], max_gap_s)):
        raise ValueError("Missing interval exceeds allowed gap for first entry estimate")
    # A stationary prefix or an instantaneous jump has no incident chord.
    first = np.argmax(np.any(points != points[0], axis=1))
    if occupies(body, points[0], points[first]-points[0]):
        raise ValueError("Record starts inside material or points inward from its surface")
    faces = tuple(supporting_faces(body))
    low, high = body.bounds_m
    possible = (np.maximum(points[:-1], points[1:]) >= low) & (np.minimum(points[:-1], points[1:]) <= high)
    for i in np.flatnonzero(possible.all(axis=1) & (np.diff(t) > 0)):
        delta = points[i+1]-points[i]
        hit = segment_entry(body, faces, points[i], delta)
        if hit:
            u, key, point = hit
            return ChordEntry(track.particle_id, (t[i], t[i+1]), t[i]+u*(t[i+1]-t[i]), point, key)
    return None
