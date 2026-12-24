"""IP local x-axis cloud. Sampling coordinates are independent of particle IDs."""

import numpy as np

from ...particles.distributions import cylinder, normal
from ...particles.release import ParticleRelease
from ...physics.kinematics import speed_m_s, thermal_sigma_m_s
from ...physics.quantities import array64, integers64, real64, vector


def thermal_cloud(species, particle_ids, samples, *, center_m, radius_m, length_m,
                  mean_energy_j, sigma_energy_j, transverse_k, time_s, cohort=None):
    """Six columns: area, azimuth, axial position, axial energy, transverse y and z."""
    p, u = integers64(particle_ids), array64(samples)
    if u.shape != (len(p), 6) or np.any((u < 0) | (u > 1)):
        raise ValueError("IP requires six quantiles in [0,1] per particle")
    position = cylinder(u[:, :3], radius_m, length_m)[:, [2, 0, 1]] + vector(center_m, 3)
    energy = normal(u[:, 3], mean_energy_j, sigma_energy_j, lower=0.)
    if np.any(energy <= 0):
        raise ValueError("Axial energy must be positive")
    sigma = thermal_sigma_m_s(species, transverse_k)
    transverse = sigma*normal(u[:, 4:]) if sigma else np.zeros((len(p), 2))
    return ParticleRelease(species, p, np.ones(len(p)), np.full(len(p), real64(time_s)), position,
                           np.column_stack((speed_m_s(species, energy), transverse)),
                           state_kind="cloud", cohort=cohort)
