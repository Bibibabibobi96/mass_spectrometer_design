"""Linear crossings of a declared plane between consecutive recorded states."""

from itertools import chain

import numpy as np

from ..geometry.shapes import boundary_distance_m, normal_component
from ..physics.quantities import array64, gap_exceeded
from .motion import SampledTrack, checked_tracks
from .observations import Observation
from .terminal import StopReason


def linear_transitions(track: SampledTrack, values, *, include_final=False, max_bracket_s=None):
    """Directed sign changes of a sampled scalar. Do not bridge touches or jumps."""
    t, p, v = track.time_s, track.position_m, track.velocity_m_s
    if not track.end.complete:
        raise ValueError("Incomplete tracks cannot establish zero crossings")
    values = array64(values)
    if values.shape != t.shape:
        raise ValueError("Align zero-crossing values to sample times")
    off = np.flatnonzero(values)
    left, right = off[:-1], off[1:]
    crossed = np.signbit(values[left]) != np.signbit(values[right])
    if np.any(crossed & (right-left > 2)):
        raise ValueError("Ambiguous crossing across consecutive zeros")
    left, right = left[crossed], right[crossed]
    if max_bracket_s is not None:
        # Exact zeros need no interpolation. This cannot certify missed recrossings.
        interp = right == left+1
        if np.any(gap_exceeded(t[left[interp]], t[right[interp]], max_bracket_s)):
            raise ValueError("Crossing interpolation bracket exceeds the declared limit")
    pairs = zip(left, right, strict=True)
    if include_final and len(t) > 1 and values[-1] == 0 and values[-2] != 0:
        pairs = chain(pairs, [(len(t)-2, len(t)-1)])
    for i, j in pairs:
        if t[i] == t[j]:
            continue
        sign = -int(np.sign(values[i]))
        if j == i + 2:
            if t[i] == t[i+1] or t[i+1] == t[j]:
                raise ValueError("Instantaneous interaction requires separate zero-crossing evidence")
            yield t[i+1], p[i+1], v[i+1], sign
        elif values[j] == 0:
            yield t[j], p[j], v[j], sign
        else:
            f = values[i] / (values[i]-values[j])
            time, point, velocity = (a[i] + f*(a[j]-a[i]) for a in (t, p, v))
            yield time, point, velocity, sign


def sampled_crossings(track: SampledTrack, plane, *, include_cutoff=False, max_bracket_s=None):
    distance = boundary_distance_m(plane, track.position_m)
    include_final = (include_cutoff and track.end.reason is StopReason.DURATION
                     and track.end.stop_s == track.time_s[-1])
    events = linear_transitions(track, distance, include_final=include_final, max_bracket_s=max_bracket_s)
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
