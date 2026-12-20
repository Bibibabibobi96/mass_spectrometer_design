"""Exact nonrelativistic motion in constant prescribed fields, without boundaries."""

from dataclasses import dataclass
from math import cos, hypot, sin

import numpy as np

from ...fields.electric import UniformField
from ...physics.kinematics import cyclotron_angular_frequency_rad_s
from ...physics.quantities import real64
from ...physics.species import Species
from ..terminal import State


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
