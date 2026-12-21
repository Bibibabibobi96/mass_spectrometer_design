"""One ideal visit from the entrance of a piecewise-linear axial potential."""

from dataclasses import dataclass

import numpy as np

from ...physics.axial import inverse_speed, positive_root, speed_scale
from ...physics.quantities import array64, immutable, integer, real64, vector


@dataclass(frozen=True)
class Reflection:
    status: str
    energy_v: float
    stage: int
    branch_v: tuple[float, float] | None
    turn_m: float | None
    end_clearance_m: float | None
    return_velocity_m_s: float | None
    round_trip_s: np.ndarray | None


def stage_response(species, *, energy_v, potentials_v, order):
    """First accessible barrier and return-time coefficients per metre of each stage."""
    w, n = real64(energy_v), integer(order)
    volts = array64(potentials_v)
    scale = speed_scale(species)
    if w <= 0 or n < 0 or volts.ndim != 1 or len(volts) < 2:
        raise ValueError("Specify positive normal energy, ordered potentials and nonnegative order")
    u = np.sign(species.charge_c)*(volts-volts[0])
    # Treat roundoff-scale residuals as threshold evidence, never as positive transmission.
    tolerance = 8*np.finfo(float).eps*(w+abs(u))
    stops = np.flatnonzero(w-u <= tolerance)
    if not len(stops):
        return "end_reached", len(u)-1, None, None, None
    k = int(stops[0])
    status = "return"
    branch = (float(max(u[:k])), float(u[k]))
    if abs(w-u[k]) <= tolerance[k]:
        if k == len(u)-1:
            return "end_touch", k, None, None, None
        if u[k+1]-w <= tolerance[k+1]:
            return "threshold", k, None, None, None
        # A nonzero force on both sides gives an isolated return, but no open stage branch.
        status, branch, n = "grid_turn", None, 0
    energy = np.zeros((n+1, k))
    energy[0] = w-u[:k]
    if n:
        energy[1] = 1.
    roots = positive_root(energy)
    times = np.zeros((n+1, len(u)-1))
    times[:, :k-1] = inverse_speed(roots[:, :-1] + roots[:, 1:])
    rise = u[k]-u[k-1]
    times[:, k-1] = roots[:, -1]/rise
    fraction = 1. if branch is None else energy[0, -1]/rise
    return status, k, branch, fraction, times*(4/scale)


def reflect(species, *, energy_v, distance_m, potential_v, order):
    """Expand round-trip time in incident normal energy per absolute charge, in volts.

    The last point is the limit of the profile. It is the backplate only for a gridded mirror.
    """
    distance = array64(distance_m)
    if (distance.ndim != 1 or len(distance) < 2 or distance[0] != 0
            or np.any(np.diff(distance) <= 0)):
        raise ValueError("Specify increasing distance from the entrance")
    w = real64(energy_v)
    volts = vector(potential_v, len(distance))
    status, k, branch, fraction, times = stage_response(
        species, energy_v=w, potentials_v=volts, order=order)
    if times is None:
        return Reflection(status, w, k, None, None, None, None, None)
    lengths = np.diff(distance)
    depth = distance[k-1] + lengths[k-1]*fraction
    return Reflection(status, w, k, branch, float(depth), float(distance[-1]-depth),
                      -speed_scale(species)*np.sqrt(w), immutable(times @ lengths))
