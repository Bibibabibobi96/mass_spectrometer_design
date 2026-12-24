"""Local time and ray expansion through a prescribed sequence of ideal planar returns."""

from dataclasses import dataclass

import numpy as np

from ...analysis.optics.focus import FocusDistance, zero_slope
from ...physics.axial import inverse_speed, speed_scale
from ...physics.quantities import array64, immutable, integer, real64, vector


@dataclass(frozen=True)
class ReflectionPath:
    """One row per crossing. Within each row, coefficient zero is the nominal value."""
    events: tuple
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    focus_shift: FocusDistance | None

    @property
    def crossings(self):
        return tuple((plane.key, direction) for plane, direction in self.events)

    def translation_slopes(self, *motions):
        """Arrival s/m for independent translations with fixed start, normals and mirror laws.

        Each argument maps installed plane keys to displacement vectors per unit length.
        Repeated visits move together. Recheck all apertures after changing the design.
        """
        target = self.events[-1][0]
        n = np.asarray(target.normal)
        adjoint = n / (self.velocity_m_s[-1, 0] @ n)
        gradients = {target.key: adjoint}
        for plane, _ in reversed(self.events[:-1:2]):
            n = np.asarray(plane.normal)
            change = -2*(adjoint @ n)*n
            gradients[plane.key] = gradients.get(plane.key, 0.) + change
            adjoint = adjoint + change

        slopes = []
        for motion in motions:
            if not motion or motion.keys() - gradients.keys():
                raise ValueError("Specify translations only for visited planes")
            slopes.append(sum(gradients[key] @ vector(axis, 3) for key, axis in motion.items()))
        return immutable(array64(slopes))


def _displacement(speed, duration):
    return np.column_stack([np.convolve(axis, duration)[:len(duration)] for axis in speed.T])


def _delay(normal_speed, scale, energy_v, response_s):
    # Compose the mirror time polynomial in W-W0 with the incoming normal energy.
    count = len(normal_speed)
    energy = np.convolve(normal_speed, normal_speed)[:count]/scale**2
    if not np.isclose(energy[0], real64(energy_v), atol=0., rtol=64*np.finfo(float).eps):
        raise ValueError("Mirror response must be centered at the incoming normal energy")
    response = array64(response_s)
    if response.ndim != 1 or len(response) < count or response[0] <= 0:
        raise ValueError("Need a positive return and sufficient coefficients on the same branch")
    energy[0] = 0.
    delay = np.zeros(count)
    for term in response[:count][::-1]:
        delay = np.convolve(delay, energy)[:count]
        delay[0] += term
    return delay


def reflection_path(species, *, time_s, position_m, velocity_m_s, visits, target, direction):
    """Compose on one parameter and clock. Each visit gives a plane, nominal W and time series in W.

    Free space between planes is equipotential. The entrance normal points into the mirror.
    The listed visits are hypotheses. Check first collisions in a continuous field model.
    """
    t, x, v = map(array64, (time_s, position_m, velocity_m_s))
    sign, scale = integer(direction), speed_scale(species)
    if (t.ndim != 1 or not len(t) or v.shape != (len(t), 3) or x.shape != v.shape or sign not in (-1, 1)):
        raise ValueError("Align time, position and velocity coefficients and choose a target direction")
    records, planes = [], {}

    def record(plane, sense):
        if planes.setdefault(plane.key, plane) != plane:
            raise ValueError("One installed plane key denotes one fixed surface")
        if not plane.in_aperture(x[0]):
            raise ValueError("Reference misses the declared aperture")
        records.append(((plane, sense), t, x, v))

    def drift(plane, sense):
        normal = sense*np.asarray(plane.normal)
        b = inverse_speed(v @ normal)
        distance = -(x @ normal)
        distance[0] = -sense*plane.signed_distance_m(x[0])
        if distance[0] <= 0:
            raise ValueError("Require strictly ordered forward crossings")
        dt = np.convolve(distance, b)[:len(t)]
        return t+dt, x+_displacement(v, dt), b

    for entrance, energy, response in visits:
        t, x, _ = drift(entrance, 1)
        record(entrance, 1)
        normal_speed = v @ entrance.normal
        delay = _delay(normal_speed, scale, energy, response)
        normal_velocity = np.outer(normal_speed, entrance.normal)
        t = t + delay
        x = x + _displacement(v-normal_velocity, delay)
        v = v - 2*normal_velocity
        record(entrance, -1)

    t, x, b = drift(target, sign)
    record(target, sign)
    events, times, points, velocities = zip(*records)
    shift = zero_slope(t[1], b[1]) if len(t) > 1 else None
    return ReflectionPath(events, immutable(np.stack(times)), immutable(np.stack(points)),
                immutable(np.stack(velocities)), shift)
