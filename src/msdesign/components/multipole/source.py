"""Flux incident on a local z plane. The experiment supplies the actual arrival times."""

import numpy as np

from ...particles.distributions import directions, disk
from ...particles.release import ParticleRelease
from ...physics.kinematics import velocity_m_s
from ...physics.quantities import array64, integers64, real64


def disk_beam(species, particle_ids, samples, *, radius_m, z_m, half_angle_rad, energy_j,
              time_s, cohort=None):
    """Uniform area and uniform solid angle about +z, with a prescribed kinetic energy."""
    p, u = integers64(particle_ids), array64(samples)
    if u.shape != (len(p), 4) or not 0 <= real64(half_angle_rad) < np.pi/2:
        raise ValueError("Incident beam needs four quantiles and forward cone")
    if np.any(array64(energy_j) <= 0):
        raise ValueError("Incident energy must be positive")
    position = np.column_stack((disk(u[:, :2], radius_m), np.full(len(p), real64(z_m))))
    velocity = velocity_m_s(species, energy_j, directions(u[:, 2:], half_angle_rad=half_angle_rad))
    return ParticleRelease(species, p, np.ones(len(p)), time_s, position, velocity,
                           state_kind="flux", cohort=cohort)
