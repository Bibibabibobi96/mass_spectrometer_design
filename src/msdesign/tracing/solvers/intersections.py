"""Directed crossings of continuous paths, open left and closed right."""

from math import acos, atan2, hypot, tau
from typing import NamedTuple

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import brentq

from ...geometry.electrodes import members
from ...geometry.material import entering, occupies, supporting_faces
from ...geometry.shapes import ObservationPlane, RadialSurface, RoundSide, TorusSide, normal_at, normal_component
from ...physics.kinematics import cyclotron_angular_frequency_rad_s
from ...physics.quantities import real64
from ..motion import gap_exceeded
from ..terminal import State
from .uniform import UniformMotion, constant_acceleration


# A ray, parabola and DOP853 step have degrees 1, 2 and 7. Tori multiply by four.
# Change basis on [-1, 1] instead of fitting powers of the experiment clock.
_NODES = {n: np.cos(np.pi*np.arange(n+1)/n) for n in (1, 2, 4, 7, 8, 14, 28)}
_INVERSE = {n: np.linalg.inv(cheb.chebvander(x, n)) for n, x in _NODES.items()}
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


def intersections(surfaces, dense, lo, hi, *, degree=7):
    """Find directed intersections with supporting surfaces before aperture selection."""
    if not surfaces:
        return
    def time(x):
        return lo + (hi-lo)*(.5 + .5*x)

    factor = max(4 if isinstance(s, TorusSide) else 1 if isinstance(s, ObservationPlane) else 2
                 for s in surfaces)
    path = dense(time(_NODES[factor*degree])).T
    for face in surfaces:
        if isinstance(face, TorusSide):
            x, y, z = face.pose.local_position(path[:, :3]).T
            rho = np.hypot(x, y)
            # The conjugate factor stays positive when R > a. Their product
            # is polynomial even though either meridian residual alone is not.
            inner = (rho-face.major_m)**2 + z*z
            outer = (rho+face.major_m)**2 + z*z
            values = (inner-face.radius_m**2)*(outer-face.radius_m**2)
            scale = np.max((inner+face.radius_m**2)*outer)
        elif not isinstance(face, ObservationPlane):
            points = path[::factor//2, :3]
            radial = face.radial_m(points)
            radius = face.radius_m(points) if isinstance(face, RoundSide) else face.radius_m
            values = np.sum(radial*radial, axis=1) - radius**2
            scale = np.max(abs(values)) + np.max(radius**2)
        else:
            points = path[::factor, :3]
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


def uniform_crossings(motion: UniformMotion, surface):
    """All directed intersections within an unforced or constant-acceleration flight."""
    dt = motion.duration_s
    qm = motion.species.charge_to_mass_c_kg
    if qm and np.any(motion.field.value.magnetic_t):
        raise ValueError("Magnetic motion is not a polynomial path")
    if not dt:
        return ()
    acceleration = qm*motion.field.value.electric_v_m

    def path(t):
        p, v = constant_acceleration(motion.initial, acceleration, t)
        return np.concatenate((p, v), axis=-1).T

    hits = intersections((surface,), path, 0., dt, degree=2 if np.any(acceleration) else 1)
    states = []
    for elapsed, _, y, _ in hits:
        if surface.in_aperture(y[:3]):
            time = motion.initial.time_s+elapsed
            if time <= (states[-1].time_s if states else motion.initial.time_s):
                raise ArithmeticError("Clock cannot resolve consecutive crossings")
            states.append(State(time, y[:3], y[3:]))
    return tuple(states)


def first_gyro_crossing(motion: UniformMotion, surface):
    """Pure magnetic helix against a longitudinal plane or parallel circular cylinder."""
    b = motion.field.value.magnetic_t
    omega = cyclotron_angular_frequency_rad_s(motion.species, b)
    if not omega or np.any(motion.field.value.electric_v_m):
        raise ValueError("Require pure magnetic gyration")
    n = b/hypot(*b)
    v = np.asarray(motion.initial.velocity_m_s)
    u = -np.cross(v, n)/omega
    w = (v - (v @ n)*n)/abs(omega)
    center = motion.initial.position_m-u
    # The transverse orbit about center is u cos(phi) + w sin(phi).
    if isinstance(surface, ObservationPlane) and not normal_component(n, surface.normal):
        a, b = u @ surface.normal, w @ surface.normal
        rhs = -surface.signed_distance_m(center)
    elif ((isinstance(surface, RadialSurface) and surface.axis is not None)
          or (isinstance(surface, RoundSide) and not surface.slope)):
        axis = surface.axis if isinstance(surface, RadialSurface) else surface.base.normal
        radius = surface.radius_m if isinstance(surface, RadialSurface) else surface.base.radius_m
        if np.any(np.cross(n, axis)):
            raise ValueError("Require a cylinder parallel to the magnetic axis")
        r = surface.radial_m(center)
        a, b = r @ u, r @ w
        rhs = (radius**2-r @ r-u @ u)/2
    else:
        raise ValueError("Require a plane or cylinder parallel to the magnetic axis")
    amplitude = hypot(a, b)
    if abs(rhs) >= amplitude:
        return None  # Disjoint, coincident or tangent.
    phase, span = atan2(b, a), acos(rhs/amplitude)
    phases = sorted(((phase+sign*span) % tau) or tau for sign in (-1, 1))
    for cycle in range(1+int(abs(omega)*motion.duration_s/tau)):
        for angle in phases:
            dt = (cycle*tau+angle)/abs(omega)
            if dt > motion.duration_s:
                return None
            t = motion.initial.time_s+dt
            if t <= motion.initial.time_s:
                raise ArithmeticError("Clock cannot resolve gyro crossing")
            state = motion.state_at(t)
            if surface.in_aperture(state.position_m):
                return state
    return None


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

    for u, face, y, _ in sorted(intersections(faces, segment, 0., 1., degree=1), key=lambda h: h[0]):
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
        hit = _first_entry(body, faces, points[i], delta)
        if hit:
            u, key, point = hit
            return ChordEntry(track.particle_id, (t[i], t[i+1]), t[i]+u*(t[i+1]-t[i]), point, key)
    return None
