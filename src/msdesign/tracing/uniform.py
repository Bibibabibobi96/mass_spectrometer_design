"""Exact nonrelativistic motion in constant prescribed fields, without boundaries."""

from dataclasses import dataclass
from math import acos, atan2, cos, hypot, sin, tau

import numpy as np

from ..fields.electric import UniformField
from ..geometry.intersections import polynomial_crossings
from ..geometry.shapes import ObservationPlane, RadialSurface, RoundSide, normal_component
from ..physics.kinematics import cyclotron_angular_frequency_rad_s
from ..physics.quantities import real64
from ..physics.species import Species
from .terminal import State


def constant_acceleration(start, acceleration_m_s2, dt):
    """Scalar or vector of elapsed times. Shared with exact axial flight."""
    t = np.asarray(dt, dtype=float)[..., None]
    dv = t * acceleration_m_s2
    v = np.asarray(start.velocity_m_s)
    return start.position_m + t*(v + .5*dv), v + dv


def _check(initial, species, field, duration_s):
    if type(initial) is not State or type(species) is not Species or type(field) is not UniformField:
        raise TypeError("Specify State, Species and a uniform field")
    if field.value.electric_v_m is None or field.value.magnetic_t is None:
        raise ValueError("Specify both E and B, including any known zeros")
    dt = real64(duration_s)
    if dt < 0:
        raise ValueError("Negative duration")
    t = real64(initial.time_s + dt)
    if dt and t == initial.time_s:
        raise ArithmeticError("Clock cannot resolve duration")
    return dt, t


def _state(initial, species, field, dt, time_s):
    if dt == 0:
        return initial
    a = species.charge_to_mass_c_kg * field.value.electric_v_m
    b = field.value.magnetic_t
    theta = cyclotron_angular_frequency_rad_s(species, b) * dt
    if not theta:
        return State(time_s, *constant_acceleration(initial, a, dt))

    # Integrate the rotation twice. Avoid subtracting the E cross B drift at small B.
    n = b / hypot(*b)
    v = np.asarray(initial.velocity_m_s)
    vp, ap = (v @ n)*n, (a @ n)*n
    vt, at = v-vp, a-ap
    cv, ca = np.cross(v, n), np.cross(a, n)
    s = sin(theta)/theta
    c = .5*(sin(.5*theta)/(.5*theta))**2 if .5*theta else .5
    d = (theta*(1/6 - theta**2*(1/120 - theta**2/5040)) if abs(theta) < .01
         else (1-s)/theta)
    velocity = vp + cos(theta)*vt + sin(theta)*cv + dt*(ap + s*at + theta*c*ca)
    travel = vp + s*vt + theta*c*cv + dt*(.5*ap + c*at + d*ca)
    return State(time_s, initial.position_m + dt*travel, velocity)


def advance_uniform(initial, species, field, *, duration_s):
    dt, end = _check(initial, species, field, duration_s)
    return _state(initial, species, field, dt, end)


@dataclass(frozen=True, slots=True)
class UniformMotion:
    initial: State
    species: Species
    field: UniformField
    duration_s: float

    def __post_init__(self):
        dt, _ = _check(self.initial, self.species, self.field, self.duration_s)
        object.__setattr__(self, "duration_s", dt)

    @property
    def end_s(self):
        return self.initial.time_s + self.duration_s

    def state_at(self, time_s):
        t = real64(time_s)
        if not self.initial.time_s <= t <= self.end_s:
            raise ValueError("Cannot extrapolate uniform motion")
        dt = self.duration_s if t == self.end_s else t-self.initial.time_s
        return _state(self.initial, self.species, self.field, dt, t)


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
        return constant_acceleration(motion.initial, acceleration, t)

    hits = polynomial_crossings((surface,), path, 0., dt, degree=2 if np.any(acceleration) else 1)
    states = []
    for elapsed, _, point, velocity, _ in hits:
        if surface.in_aperture(point):
            time = motion.initial.time_s+elapsed
            if time <= (states[-1].time_s if states else motion.initial.time_s):
                raise ArithmeticError("Clock cannot resolve consecutive crossings")
            states.append(State(time, point, velocity))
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
