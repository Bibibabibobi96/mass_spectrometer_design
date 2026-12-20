"""Stable closed-form roots in piecewise uniform, possibly pulsed axial fields."""

from math import copysign, inf, isfinite, sqrt
from sys import float_info

from .axial import ballistic, propagate


def _cross_time(z, target, velocity, acceleration):
    """First root on the monotone branch, and axial speed at that root."""
    dz = target - z
    kinetic = velocity**2
    work = 2*acceleration*dz
    discriminant = kinetic + work
    # Account for rounded coordinates, subtraction, and kinetic/work terms.
    bound = 8*float_info.epsilon*(kinetic + abs(work) + abs(acceleration)*(abs(z)+abs(target)))
    if discriminant < -bound:
        return inf, 0.
    speed = copysign(sqrt(discriminant) if work >= 0 or discriminant > bound else 0., dz)
    denominator = velocity + speed
    return (2*dz/denominator if denominator else inf), speed


def _advance(start, acceleration, edge, deadline, planes):
    t, z, vz = start.time_s, start.position_m[2], start.velocity_m_s[2]
    direction = vz or acceleration
    edge_dt, speed = _cross_time(z, edge, vz, acceleration) if direction else (inf, 0.)
    turn_dt = -vz/acceleration if vz*acceleration < 0 else inf
    if isfinite(edge_dt) and not speed:
        edge_dt = turn_dt
    physical = min(edge_dt, turn_dt)
    # A physical endpoint can round to the represented deadline on the absolute clock.
    dt = physical if t + physical == deadline else min(physical, deadline-t)
    point, velocity = ballistic(start, acceleration, dt)
    if dt == edge_dt:
        point[2], velocity[2] = edge, speed
    elif dt == turn_dt:
        velocity[2] = 0.

    crossings = []
    for i, plane in enumerate(planes):
        if direction*(plane.z_m-z) <= 0:
            continue
        elapsed, axial_speed = _cross_time(z, plane.z_m, vz, acceleration)
        if not axial_speed or elapsed > physical or (elapsed > dt and t + elapsed != deadline):
            continue
        p, v = ballistic(start, acceleration, elapsed)
        p[2], v[2] = plane.z_m, axial_speed
        crossings.append((elapsed, i, p, v))
    return dt, point, velocity, crossings


def trace_axial(source, field, *, planes=(), stop_s=None, duration_s=None, end_electrodes=(), stop_on=None, trial=None):
    """Propagate exact constant-acceleration segments, including waits and reversals."""
    return propagate(source, field, planes, stop_s, duration_s, end_electrodes, stop_on,
                     advance=_advance, method="exact_piecewise_axial_v3", trial=trial)
