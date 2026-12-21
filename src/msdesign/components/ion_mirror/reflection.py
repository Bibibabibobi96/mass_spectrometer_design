"""Axial mirror energy and ideal piecewise-linear electrostatic reflection."""
from dataclasses import dataclass
from math import sqrt

import numpy as np

from ...physics.kinematics import electrostatic_work_j, kinetic_energy_j
from ...physics.quantities import array64, real64


@dataclass(frozen=True)
class Reflection:
    turn_m: float
    round_trip_s: float
    return_velocity_m_s: float
    entrance_axial_energy_j: float


def reflect(species, axial_velocity_m_s: float, distance_m, potential_v) -> Reflection:
    """Propagate along increasing inward distance, then back to the entrance.

    Potential is interpolated linearly in each interval. A positive residual
    barrier is required except at the exact edge of a segment; a flat segment
    at zero speed is not an isolated turn.
    """
    distance, potential = array64(distance_m), array64(potential_v)
    axial_velocity_m_s = real64(axial_velocity_m_s)
    if (distance.shape != potential.shape or distance.ndim != 1 or len(distance) < 2
            or distance[0] != 0 or np.any(np.diff(distance) <= 0)
            or axial_velocity_m_s <= 0):
        raise ValueError("invalid axial mirror profile or incoming velocity")
    energy = kinetic_energy_j(species, axial_velocity_m_s)
    work = electrostatic_work_j(species, potential[0], potential)
    remaining = energy + work
    # Do not infer transmission or a turn branch from cancellation at a node.
    at_limit = np.abs(remaining) <= 8*np.finfo(float).eps*(energy + np.abs(work))
    time_s = 0.
    for index, length in enumerate(np.diff(distance)):
        vin = sqrt(2 * remaining[index] / species.mass_kg)
        if at_limit[index + 1] or remaining[index + 1] < 0:
            if at_limit[index + 1]:
                if index + 2 == len(distance) or at_limit[index + 2] or remaining[index + 2] > 0:
                    raise ValueError("No isolated return at the zero-speed boundary")
                travelled = length
            else:
                travelled = length * remaining[index] / (remaining[index] - remaining[index + 1])
            return Reflection(float(distance[index] + travelled),
                              2 * (time_s + 2 * travelled / vin), -axial_velocity_m_s, energy)
        vout = sqrt(2 * remaining[index + 1] / species.mass_kg)
        time_s += 2 * length / (vin + vout)
    raise ValueError("the supplied axial profile does not turn the particle")
