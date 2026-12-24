"""Linear crossings of a declared plane between consecutive recorded states."""

import numpy as np

from ..geometry.shapes import boundary_distance_m, normal_component
from ..physics.quantities import array64, gap_exceeded, integer, real64
from .motion import SampledTrack, checked_tracks
from .observations import Observation
from .terminal import StopReason


def linear_transitions(track: SampledTrack, values, *, include_final=False, max_bracket_s=None):
    """Directed sign changes of a sampled scalar. Do not bridge touches or jumps."""
    values = array64(values)
    if values.shape != track.time_s.shape:
        raise ValueError("Align zero-crossing values to sample times")
    yield from _transitions(track, (values,), include_final, max_bracket_s)


def _pairs(blocks, include_final):
    # Carry the last off-plane value and its original row even across all-zero tiles.
    previous = None
    start = 0
    for values in blocks:
        off = np.flatnonzero(values)
        if len(off):
            signs = np.signbit(values[off])
            if previous is not None and np.signbit(previous[1]) != signs[0]:
                yield *previous, start+off[0], values[off[0]]
            for k in np.flatnonzero(signs[:-1] != signs[1:]):
                i, j = off[k:k+2]
                yield start+i, values[i], start+j, values[j]
            previous = start+off[-1], values[off[-1]]
        start += len(values)
    if include_final and previous is not None and previous[0] == start-2:
        yield *previous, start-1, 0.


def _transitions(track, blocks, include_final, max_bracket_s):
    t, p, v = track.time_s, track.position_m, track.velocity_m_s
    if not track.end.complete:
        raise ValueError("Incomplete tracks cannot establish zero crossings")
    if max_bracket_s is not None and real64(max_bracket_s) <= 0:
        raise ValueError("Maximum sample gap must be positive")
    for i, a, j, b in _pairs(blocks, include_final):
        if j > i+2:
            raise ValueError("Ambiguous crossing across consecutive zeros")
        if t[i] == t[j]:
            continue
        sign = -int(np.sign(a))
        if j == i + 2:
            if t[i] == t[i+1] or t[i+1] == t[j]:
                raise ValueError("Instantaneous interaction requires separate zero-crossing evidence")
            yield t[i+1], p[i+1], v[i+1], sign
        elif not b:
            yield t[j], p[j], v[j], sign
        else:
            if max_bracket_s is not None and gap_exceeded(t[i], t[j], max_bracket_s):
                raise ValueError("Crossing interpolation bracket exceeds the declared limit")
            f = a / (a-b)
            time, point, velocity = (x[i] + f*(x[j]-x[i]) for x in (t, p, v))
            yield time, point, velocity, sign


def sampled_crossings(track: SampledTrack, plane, *, include_cutoff=False, max_bracket_s=None, block_size=8192):
    size = integer(block_size)
    if size < 1:
        raise ValueError("Require a positive number of samples")
    blocks = (array64(boundary_distance_m(plane, track.position_m[i:i+size]))
              for i in range(0, len(track.time_s), size))
    include_final = (include_cutoff and track.end.reason is StopReason.DURATION
                     and track.end.stop_s == track.time_s[-1])
    events = _transitions(track, blocks, include_final, max_bracket_s)
    for time, point, velocity, sign in events:
        point = point - plane.signed_distance_m(point)*np.asarray(plane.normal)
        if sign*normal_component(velocity, plane.normal) > 0 and plane.in_aperture(point):
            yield float(time), point, velocity, sign


def observe_tracks(source, tracks, planes, *, method, max_bracket_s=None):
    """Extract passive crossings from ordered SI histories, without touching a solver."""
    planes, tracks = tuple(planes), checked_tracks(source, tracks)
    origin = tracks[0].origin if tracks else None
    if not planes:
        return Observation.from_ends(source, (t.end for t in tracks), method=method, origin=origin)
    rows = []
    for track, birth in zip(tracks, source.time_s, strict=True):
        if (track.time_s[0] != birth
                or (track.end.stop_s is not None and track.time_s[-1] != track.end.stop_s)):
            raise ValueError("Full crossing record must cover birth and known stop")
        for index, plane in enumerate(planes):
            counts = {-1: 0, 1: 0}
            events = sampled_crossings(track, plane, include_cutoff=True, max_bracket_s=max_bracket_s)
            for time, point, velocity, sign in events:
                counts[sign] += 1
                rows.append((track.particle_id, time, point, velocity, index, sign, counts[sign]))
    return Observation.from_crossings(source, planes, rows, (t.end for t in tracks), method=method, origin=origin)
