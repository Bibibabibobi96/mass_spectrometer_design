"""Linear crossings of a declared plane between consecutive recorded states."""

from itertools import chain

import numpy as np

from ..physics.quantities import array64, boolean


def track_columns(time_s, position_m, velocity_m_s, *, coverage_complete):
    t, p, v = map(array64, (time_s, position_m, velocity_m_s))
    if (not boolean(coverage_complete) or t.ndim != 1 or len(t) < 2 or p.shape != (len(t), 3)
            or v.shape != p.shape or not np.all(np.diff(t) > 0)):
        raise ValueError("穿面需要完整、严格递增的时刻和对应的三维位置与速度")
    return t, p, v


def sampled_crossings(t, p, v, plane, *, include_final=False):
    """Use checked columns. A single on-plane sample needs opposite sides to rule out a touch."""
    distance = plane.signed_distance_m(p)
    off = np.flatnonzero(distance)
    left, right = off[:-1], off[1:]
    crossed = (np.signbit(distance[left]) != np.signbit(distance[right])) & (right-left <= 2)
    pairs = zip(left[crossed], right[crossed], strict=True)
    if include_final and len(t) > 1 and distance[-1] == 0 and distance[-2] != 0:
        pairs = chain(pairs, [(len(t)-2, len(t)-1)])
    for i, j in pairs:
        sign = -int(np.sign(distance[i]))
        if j == i + 2:
            time, point, velocity = t[i+1], p[i+1], v[i+1]
        else:
            fraction = distance[i] / (distance[i] - distance[j])
            time, point, velocity = (a[i] + fraction*(a[j]-a[i]) for a in (t, p, v))
            point = point - plane.signed_distance_m(point) * np.asarray(plane.normal)
        if sign * (velocity @ plane.normal) > 0 and plane.in_aperture(point):
            yield float(time), point, velocity, sign
