"""Ideal static extraction. Differentiate the crossing, never a choice between events."""

from dataclasses import dataclass

import numpy as np

from ...analysis.optics.focus import zero_slope
from ...fields.electric import AxialField
from ...physics.axial import inverse_speed, positive_root, speed_scale
from ...physics.quantities import immutable, integer, real64, vector


@dataclass(frozen=True)
class Exit:
    """Coefficients about the supplied birth. Times refer to the experiment clock."""
    variable: str
    center: float
    first_zone: int
    gap_times_s: np.ndarray
    time_s: np.ndarray
    speed_m_s: np.ndarray
    axial_energy_v: np.ndarray
    field_gain_v: float

    @property
    def focus(self):
        return zero_slope(self.time_s[1], inverse_speed(self.speed_m_s)[1])

    def exit_ray(self, *, start_xy_m, transverse_velocity_m_s, exit_z_m):
        """Position and velocity coefficients in an aligned frame, at fixed transverse launch."""
        xy = vector(start_xy_m, 2)
        transverse = vector(transverse_velocity_m_s, 2)
        position = np.zeros((len(self.time_s), 3))
        position[:, :2] = np.outer(self.gap_times_s.sum(axis=1), transverse)
        position[0] += (*xy, real64(exit_z_m))
        velocity = np.zeros_like(position)
        velocity[0, :2] = transverse
        velocity[:, 2] = self.speed_m_s
        return immutable(position), immutable(velocity)


def _gaps(accelerator, species, potentials_v, z):
    field = AxialField.from_potentials(accelerator.edges_m, potentials_v)
    edges = field.edges_m
    i = int(edges.searchsorted(z)) - 1
    if i < 0 or i >= len(edges)-1 or z == edges[i+1]:
        raise ValueError("Birth must lie strictly inside one gap")
    return i, edges[i:], species.charge_to_mass_c_kg * field.ez_v_m[i:]


def static_exit(accelerator, species, *, potentials_v, birth_z_m, birth_vz_m_s, birth_time_s,
                variable, order, velocity_gradient_s_inv=0.):
    """Expand first forward extraction in position, axial velocity or common-clock birth time."""
    z, v, t, k = map(real64, (birth_z_m, birth_vz_m_s, birth_time_s, velocity_gradient_s_inv))
    n = integer(order) + 1
    centers = {"position": z, "velocity": v, "birth_time": t}
    if n < 2 or variable not in centers or (k and variable != "position"):
        raise ValueError("Specify a positive order and one variable, with a gradient only for position")
    scale = speed_scale(species)
    i, edges, a = _gaps(accelerator, species, potentials_v, z)
    if v <= 0 and (a[0] <= 0 or v*v >= (1-8*np.finfo(float).eps)*2*a[0]*(z-edges[0])):
        raise ValueError("No direct extraction before rest or the upstream boundary")

    # v_j^2 = v^2 + 2 sum(a_i d_i). Only the first distance varies.
    widths = np.diff(np.r_[z, edges[1:]])
    dz = float(variable == "position")
    dv = k if dz else float(variable == "velocity")
    squared = np.zeros((n, len(a)))
    gains = np.cumsum(2*a*widths)
    squared[0] = v*v + gains
    squared[1] = 2*(v*dv - a[0]*dz)
    if n > 2:
        squared[2] = dv*dv
    if np.any(squared[0] <= 8*np.finfo(float).eps*(v*v + np.cumsum(abs(2*a*widths)))):
        raise ValueError("A forward crossing is blocked or at a zero-speed boundary")
    speed = positive_root(squared)
    times = np.empty_like(speed)
    initial = np.zeros(n)
    initial[:2] = v, dv
    if v < 0:
        # The time includes the initial reversal. Avoid cancellation in v + v1.
        times[:, 0] = (speed[:, 0] - initial) / a[0]
    else:
        factor = 2*inverse_speed(speed[:, 0] + initial)
        times[:, 0] = widths[0]*factor
        times[1:, 0] -= dz*factor[:-1]
    times[:, 1:] = 2*widths[1:]*inverse_speed(speed[:, :-1] + speed[:, 1:])
    arrival = times.sum(axis=1)
    arrival[:2] += t, float(variable == "birth_time")
    return Exit(variable, centers[variable], i+1, immutable(times), immutable(arrival),
                immutable(speed[:, -1]), immutable(squared[:, -1]/scale**2), float(gains[-1]/scale**2))


@dataclass(frozen=True)
class Envelope:
    min_energy_z_m: float
    max_energy_z_m: float
    exit_energy_bounds_v: tuple[float, float]
    crossing_margin_v: float
    upstream_clearance_m: float | None


def extraction_envelope(accelerator, species, *, potentials_v, z_interval_m, birth_z_m,
                        birth_vz_m_s, velocity_gradient_s_inv):
    """Exact limits of an affine bunch in one gap. Energies are formal until margins pass."""
    lo, hi = vector(z_interval_m, 2)
    z, v, k = map(real64, (birth_z_m, birth_vz_m_s, velocity_gradient_s_inv))
    scale = speed_scale(species)
    _, edges, a = _gaps(accelerator, species, potentials_v, z)
    if not edges[0] < lo <= z <= hi < edges[1]:
        raise ValueError("Specify one birth interval strictly inside the reference gap")
    candidates = [lo, hi]
    if k:
        rest = z-v/k
        if lo < rest < hi:
            candidates.append(rest)
        vertex = z + (a[0]-k*v)/k**2
        if lo < vertex < hi:
            candidates.append(vertex)
    positions = np.array(candidates)
    velocities = v + k*(positions-z)
    first = (velocities**2 + 2*a[0]*(edges[1]-positions))/scale**2
    later = np.r_[0., np.cumsum(2*a[1:]*np.diff(edges[1:]))]/scale**2
    low, high = first.argmin(), first.argmax()
    clearance = None
    if min(velocities) <= 0:
        if a[0] <= 0:
            raise ValueError("A stationary or backward birth cannot be extracted in this gap")
        # On the backward part this clearance is concave, with a safe zero-velocity endpoint.
        clearance = min(x-edges[0]-u*u/(2*a[0]) for x, u in zip(positions, velocities) if u <= 0)
    return Envelope(positions[low], positions[high], (first[low]+later[-1], first[high]+later[-1]),
                    first[low]+min(later), clearance)
