"""Independent surface draws, physical births and explicit numerical launch."""
from dataclasses import dataclass, replace
from math import cos, tau

import numpy as np

from ...particles.release import ParticleRelease
from ...particles.streams import particle_rngs
from ...physics.emission import thermionic_current_density
from ...physics.kinematics import BOLTZMANN_J_K
from ...physics.quantities import array64, immutable, integers64, real64
from ...physics.species import ELEMENTARY_CHARGE_C, electron
from .geometry import HelicalFilament


@dataclass(frozen=True)
class Emission:
    physical: ParticleRelease
    normals: np.ndarray
    temperature_k: np.ndarray
    body: str
    clearance_m: float | None

    def launch(self, offset_m=0.):
        """Apply once in the same frame. Check installed clearances separately."""
        offset = real64(offset_m)
        if offset < 0 or (self.clearance_m is not None and offset >= self.clearance_m):
            raise ValueError("Offset must be nonnegative and clear adjacent turns")
        return replace(self.physical, position_m=self.physical.position_m + offset*self.normals)


def thermal_emission(emitter, particle_ids, *, temperature_k, seed, sample_group, time_s=0.,
                     cohort=None, calibrated_a=None, work_function_j=None, richardson_a_m2_k2=None):
    """Uniform area proposal. A spatial temperature callable receives local (n,3) positions."""
    particle_ids, time_s = integers64(particle_ids), real64(time_s)
    count = len(particle_ids)
    helix = isinstance(emitter, HelicalFilament)
    correction = emitter.wire_radius_m*emitter.path.curvature_m_inv if helix else 0.
    u, azimuth, energy, first, second = np.empty((5, count))
    for i, rng in enumerate(particle_rngs(seed, particle_ids, "surface_emission", sample_group=sample_group)):
        u[i] = rng.random()
        energy[i] = rng.exponential()
        first[i], second[i] = rng.standard_normal(2)
        while True:
            phi = rng.uniform(0, tau)
            if not correction or rng.random()*(1+correction) <= 1+correction*cos(phi):
                azimuth[i] = phi
                break
    points, normal, tangent = emitter.surface(u, azimuth)
    if temperature_k is None:
        raise ValueError("Missing emission temperature")
    temp = array64(temperature_k(immutable(points)) if callable(temperature_k) else real64(temperature_k))
    if temp.shape not in ((), (count,)) or np.any(temp <= 0):
        raise ValueError("Specify positive temperature per surface point")
    temp = immutable(np.broadcast_to(temp, (count,)))
    speed = np.sqrt(BOLTZMANN_J_K*temp/electron().mass_kg)
    velocity = speed[:, None]*(normal*np.sqrt(2*energy[:, None]) + tangent*first[:, None]
                               + np.cross(normal, tangent)*second[:, None])
    weights, kind, basis = np.ones(count), "relative", None
    if work_function_j is not None or richardson_a_m2_k2 is not None:
        if calibrated_a is not None or not count:
            raise ValueError("Choose one intensity basis and supply nonempty area samples")
        density = thermionic_current_density(temp, work_function_j, richardson_a_m2_k2)
        weights = density*(emitter.area_m2/count/ELEMENTARY_CHARGE_C)
        kind, basis = "rate", "Richardson-Dushman uniform-area importance sampling"
    elif calibrated_a is not None:
        current = real64(calibrated_a)
        if not count or current < 0:
            raise ValueError("Specify nonnegative calibrated current and nonempty area samples")
        weights.fill(current/count/ELEMENTARY_CHARGE_C)
        kind, basis = "rate", "calibrated emitted current with uniform area density"
    release = ParticleRelease(electron(), particle_ids, weights, np.full(count, time_s), points, velocity,
                              cohort=cohort, weight_kind=kind, weight_basis=basis)
    return Emission(release, immutable(normal), temp, emitter.body.name, emitter.clearance_m if helix else None)
