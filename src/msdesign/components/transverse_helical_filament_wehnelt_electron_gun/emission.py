"""SI design and test-particle physics for the transverse tungsten filament gun."""

from dataclasses import asdict, dataclass
from math import cos, pi
import json
from pathlib import Path

import numpy as np

from ...analysis.population import tally
from ...particles.release import ParticleRelease, ids
from ...particles.sampling import particle_rngs
from ...physics.quantities import array64, real64, vector
from ...physics.species import ELEMENTARY_CHARGE_C, electron

from .geometry import GunGeometry

BOLTZMANN_J_K = 1.380649e-23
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
            raise ValueError("须同时指定灯丝、Wehnelt 和阳极的电势")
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
                raise ValueError("缺少电极电势")
            model["potentials_v"] = {"filament": self.cathode_v, "wehnelt": self.wehnelt_v,
                                     "anode": self.anode_v}
            model["vacuum_permittivity_relative"] = 1.0
        if stage == "emission":
            if self.temperature_k is None:
                raise ValueError("缺少发射温度")
            model["emission"] = {"body": "filament", "region": "lateral", "direction": "outward",
                                 "temperature_k": self.temperature_k, "species": asdict(electron()),
                                 "legacy_mass_kg": LEGACY_ELECTRON_MASS_KG,
                                 "weighting": "unweighted_test_particles",
                                 "collection": "post_anode_plane"}
        elif stage not in ("geometry", "electrostatics"):
            raise ValueError("Unknown gun construction stage.")
        return model

    def save(self, path, stage):
        Path(path).write_text(json.dumps(self.snapshot(stage), allow_nan=False, indent=2), encoding="utf-8")

    @classmethod
    def reopen(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        voltages = data.get("potentials_v", {})
        model = cls(GunGeometry(**data["geometry"]), data.get("emission", {}).get("temperature_k"),
                    voltages.get("filament"), voltages.get("wehnelt"), voltages.get("anode"))
        if data != model.snapshot(data["stage"]):
            raise ValueError("Stored gun stage contradicts its construction parameters.")
        return data["stage"], model

    def release(self, particle_ids, *, seed, sample_group, time_s=0.0, cohort=None):
        """Uniform swept lateral area and flux-weighted Maxwellian velocities."""
        if self.temperature_k is None:
            raise ValueError("缺少发射温度")
        particle_ids, time_s = ids(particle_ids), real64(time_s)
        count = len(particle_ids)
        g = self.geometry
        slope = g.pitch_m / (2 * pi)
        correction = g.wire_radius_m * g.coil_radius_m / (slope**2 + g.coil_radius_m**2)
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
        tangent = np.column_stack((np.full(count, slope), -g.coil_radius_m * np.sin(theta),
                                   g.coil_radius_m * np.cos(theta)))
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        radial = np.column_stack((np.zeros(count), np.cos(theta), np.sin(theta)))
        binormal = np.cross(tangent, radial)
        normal = radial * np.cos(azimuth[:, None]) + binormal * np.sin(azimuth[:, None])
        center = g.filament_center_m(theta / (2*pi) + g.turns / 2)
        species = electron()
        thermal_speed = np.sqrt(BOLTZMANN_J_K * self.temperature_k / species.mass_kg)
        velocity = thermal_speed * (normal * np.sqrt(2 * energy[:, None]) + tangent * first[:, None]
                                    + np.cross(normal, tangent) * second[:, None])
        return ParticleRelease(species, particle_ids, np.ones(count), np.full(count, time_s),
                               center + g.wire_radius_m * normal, velocity, cohort=cohort)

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
