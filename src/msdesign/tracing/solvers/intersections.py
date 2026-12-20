"""Intersections of one accepted DOP853 continuous step, open left, closed right."""

from typing import NamedTuple

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import brentq

from ...geometry.electrodes import members
from ...geometry.material import entering, occupies, supporting_faces
from ...geometry.shapes import RoundSide, normal_at, normal_component
from ...physics.quantities import real64
from ..motion import gap_exceeded


# Position has degree 7. A cylinder's squared radial equation has degree 14.
# Change basis on [-1, 1] instead of fitting powers of the experiment clock.
_NODES = np.cos(np.pi*np.arange(15)/14)
_INVERSE = {n: np.linalg.inv(cheb.chebvander(_NODES[::14//n], n)) for n in (7, 14)}
_EPS = np.finfo(float).eps


def _brackets(values, noise):
    """Split at every interior extremum, including turns between sampling nodes."""
    c = _INVERSE[len(values)-1] @ values
    if abs(c[0]) > np.sum(abs(c[1:])) + noise:
        return
    c = cheb.chebtrim(c, noise)
    if len(c) < 2:
        return
    extrema = cheb.chebroots(cheb.chebder(c))
    knots = [-1., *(r.real for r in extrema if not r.imag and -1 < r.real < 1), 1.]
    y = cheb.chebval(knots, c)
    y[0], y[-1] = values[-1], values[0]
    y[abs(y) <= noise] = 0.
    for i, a in enumerate(y[:-1]):
        b = y[i+1]
        if a*b < 0:
            yield knots[i], knots[i+1]
        elif a and not b and i+2 == len(y):
            yield 1., 1.


def intersections(surfaces, dense, lo, hi):
    """Find directed intersections with supporting surfaces before aperture selection."""
    if not surfaces:
        return
    def time(x):
        return lo + (hi-lo)*(.5 + .5*x)

    stride = 1 if any(isinstance(s, RoundSide) for s in surfaces) else 2
    path = dense(time(_NODES[::stride])).T
    for face in surfaces:
        if isinstance(face, RoundSide):
            radial = face.radial_m(path[:, :3])
            radius = face.radius_m(path[:, :3])
            values = np.sum(radial*radial, axis=1) - radius**2
            scale = np.max(abs(values)) + np.max(radius**2)
        else:
            points = path[::2//stride, :3]
            values = face.signed_distance_m(points)
            scale = np.max(np.abs(points) @ np.abs(face.normal)) + np.max(abs(values))
        for a, b in _brackets(values, 32*_EPS*scale):
            dt = hi if a == b else brentq(lambda t: face.signed_distance_m(dense(t)[:3]),
                                         time(a), time(b), xtol=np.nextafter(0., 1.))
            if dt <= lo:
                raise ArithmeticError("Cannot resolve adjacent intersections, refine integration step")
            y = dense(dt)
            if isinstance(face, RoundSide) and not face.in_aperture(y[:3]):
                continue
            n = normal_at(face, y[:3])
            vn = normal_component(y[3:], n)
            if abs(vn) <= 64*_EPS*np.max(abs(path[:, 3:] @ n)):
                continue  # tangency, including a turn exactly at the right endpoint
            y[:3] -= face.signed_distance_m(y[:3])*n
            yield dt, face, y, vn > 0


class ChordEntry(NamedTuple):
    particle_id: int
    bracket_s: tuple[float, float]
    time_s: float
    position_m: tuple[float, float, float]
    surface: tuple[str, str]


def _first_entry(body, faces, start, delta):
    def segment(u):
        point = start + np.asarray(u)[..., None]*delta
        return np.concatenate((point, np.broadcast_to(delta, point.shape)), axis=-1).T

    for u, face, y, _ in sorted(intersections(faces, segment, 0., 1.), key=lambda h: h[0]):
        if face.in_aperture(y[:3]) and entering(body, y[:3], delta):
            return u, face.key, tuple(y[:3])
    return None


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
            hit = _first_entry(body, faces, p, v*duration)
            if hit:
                u, _, point = hit
                hits.append((u*duration, (name, body.name), point))
        hits.sort()
        if len(hits) > 1 and hits[1][0]-hits[0][0] <= 64*_EPS*duration:
            raise ValueError("Ambiguous simultaneous first entry into multiple solids")
        result.append(hits[0] if hits else None)
    return tuple(result)


def first_chord_entry(track, body, *, max_gap_s):
    """First chord crossing, never a proof of contact or clearance of a curved path."""
    if not track.end.complete:
        raise ValueError("First entry estimate requires complete record")
    points, t = track.position_m, track.time_s
    if np.any(gap_exceeded(t[:-1], t[1:], max_gap_s)):
        raise ValueError("Missing interval exceeds allowed gap for first entry estimate")
    faces = tuple(supporting_faces(body))
    low, high = body.bounds_m
    possible = (np.maximum(points[:-1], points[1:]) >= low) & (np.minimum(points[:-1], points[1:]) <= high)
    for i in np.flatnonzero(possible.all(axis=1) & (np.diff(t) > 0)):
        delta = points[i+1]-points[i]
        hit = _first_entry(body, faces, points[i], delta)
        if hit:
            u, key, point = hit
            return ChordEntry(track.particle_id, (t[i], t[i+1]), t[i]+u*(t[i+1]-t[i]), point, key)
    return None
