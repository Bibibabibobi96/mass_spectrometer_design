"""SI design and test-particle physics for the transverse tungsten filament gun."""

from dataclasses import asdict, dataclass
from math import cos, pi

import numpy as np

from ...analysis.population import tally
from ...particles.release import ParticleRelease, ids
from ...particles.streams import particle_rngs
from ...physics.kinematics import thermal_sigma_m_s
from ...physics.quantities import array64, real64, vector
from ...physics.species import ELEMENTARY_CHARGE_C, electron

from .geometry import GunGeometry

LEGACY_ELECTRON_MASS_KG = 9.1093837139e-31


@dataclass(frozen=True)
class ElectronGun:
    geometry: GunGeometry = GunGeometry()
    temperature_k: float | None = 2700.0
    cathode_v: float | None = 0.0
    wehnelt_v: float | None = -0.5
    anode_v: float | None = 70.0

    @property
    def electrodes(self):
        return self.geometry.electrodes

    def __post_init__(self):
        if sum(v is None for v in (self.cathode_v, self.wehnelt_v, self.anode_v)) not in (0, 3):
            raise ValueError("Specify filament, Wehnelt and anode potentials together")
        for name in ("temperature_k", "cathode_v", "wehnelt_v", "anode_v"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, real64(getattr(self, name)))
        if self.temperature_k is not None and self.temperature_k <= 0:
            raise ValueError("Emission temperature must be finite and positive.")

    def snapshot(self, stage):
        model = {"stage": stage, "geometry": asdict(self.geometry), "materials": {"filament": "tungsten"},
                 "helix_axis": "+x", "handedness": "right", "beam_axis": "+z"}
        if stage in ("electrostatics", "emission"):
            if self.cathode_v is None:
                raise ValueError("Missing electrode potentials")
            model["potentials_v"] = {"filament": self.cathode_v, "wehnelt": self.wehnelt_v,
                                     "anode": self.anode_v}
            model["vacuum_permittivity_relative"] = 1.0
        if stage == "emission":
            if self.temperature_k is None:
                raise ValueError("Missing emission temperature")
            model["emission"] = {"body": "filament", "region": "lateral", "direction": "outward",
                                 "temperature_k": self.temperature_k, "species": asdict(electron()),
                                 "legacy_mass_kg": LEGACY_ELECTRON_MASS_KG,
                                 "weighting": "unweighted_test_particles",
                                 "collection": "post_anode_plane"}
        elif stage not in ("geometry", "electrostatics"):
            raise ValueError("Unknown gun construction stage.")
        return model

    @classmethod
    def from_snapshot(cls, data):
        voltages = data.get("potentials_v", {})
        model = cls(GunGeometry(**data["geometry"]), data.get("emission", {}).get("temperature_k"),
                    voltages.get("filament"), voltages.get("wehnelt"), voltages.get("anode"))
        if data != model.snapshot(data["stage"]):
            raise ValueError("Stored gun stage contradicts its construction parameters.")
        return data["stage"], model

    def release(self, particle_ids, *, seed, sample_group, time_s=0.0, cohort=None, offset_m=0.):
        """Sample the physical surface first. An explicit offset changes only the launch point."""
        if self.temperature_k is None:
            raise ValueError("Missing emission temperature")
        particle_ids, time_s = ids(particle_ids), real64(time_s)
        count = len(particle_ids)
        g = self.geometry
        offset = real64(offset_m)
        if not 0 <= offset < g.launch_clearance_m:
            raise ValueError("Emission offset must be nonnegative and clear adjacent turns and cup")
        path, pose = g.filament_path(), g.filament_placement
        correction = g.wire_radius_m * path.curvature_m_inv
        theta, azimuth, energy, first, second = np.empty((5, count))
        streams = particle_rngs(seed, particle_ids, "filament_emission", sample_group=sample_group)
        for i, rng in enumerate(streams):
            theta[i] = rng.uniform(-pi * g.turns, pi * g.turns)
            energy[i] = rng.exponential()
            first[i], second[i] = rng.standard_normal(2)
            # A rejected point consumes draws only for this particle.
            while True:
                angle = rng.uniform(0, 2 * pi)
                if rng.random() * (1 + correction) <= 1 + correction * cos(angle):
                    azimuth[i] = angle
                    break
        points, normal, tangent = path.tube_surface(theta / (2*pi) + g.turns / 2, azimuth, g.wire_radius_m)
        species = electron()
        thermal_speed = thermal_sigma_m_s(species, self.temperature_k)
        velocity = thermal_speed * (normal * np.sqrt(2 * energy[:, None]) + tangent * first[:, None]
                                    + np.cross(normal, tangent) * second[:, None])
        return ParticleRelease(species, particle_ids, np.ones(count), np.full(count, time_s),
                               pose.position(points + offset*normal), pose.vector(velocity), cohort=cohort)

    def utilization(self, release, outcomes, collected_energy_j, *,
                    usable_energy_window_j=(60 * ELEMENTARY_CHARGE_C, 75 * ELEMENTARY_CHARGE_C)):
        """Use all emitted particles in the denominator, retaining every terminal category."""
        if release.species != electron():
            raise ValueError("Emission must consist of electrons.")
        release.rows_for(outcomes, coverage="complete")
        if any(
            result not in {"back_bombardment", "transmitted", "collected", "lost", "timeout"}
            for result in outcomes.values()
        ):
            raise ValueError("Terminal outcomes must cover the emitted population.")
        collected = {p for p, outcome in outcomes.items() if outcome == "collected"}
        rows = release.rows_for(collected_energy_j, coverage="subset")
        energies = array64(list(collected_energy_j.values()))
        if set(collected_energy_j) != collected or energies.shape != rows.shape or np.any(energies < 0):
            raise ValueError("Collected electrons require finite kinetic energies.")
        low, high = vector(usable_energy_window_j, 2)
        if not 0 <= low <= high:
            raise ValueError("Usable energy window must be finite, ordered and nonnegative.")
        release.require_population()
        population = tally(release.weight)
        weights = release.weight[rows]
        usable = (low <= energies) & (energies <= high)
        return {
            "terminal": dict(outcomes),
            "population": population,
            "usable_energy_window_j": (low, high),
            "collection_fraction": tally(weights).weight_ratio_to(population),
            "usable_fraction": tally(weights[usable]).weight_ratio_to(population),
        }
