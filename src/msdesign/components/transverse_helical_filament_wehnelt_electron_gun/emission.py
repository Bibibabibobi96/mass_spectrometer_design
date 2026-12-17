"""SI design and test-particle physics for the transverse tungsten filament gun."""

from dataclasses import asdict, dataclass, fields
from math import cos, pi, sin
import json
from pathlib import Path

import numpy as np

from ...particles.release import ParticleRelease
from ...physics.quantities import integer, real64
from ...physics.species import ELEMENTARY_CHARGE_C, electron

BOLTZMANN_J_K = 1.380649e-23
LEGACY_ELECTRON_MASS_KG = 9.1093837139e-31


@dataclass(frozen=True)
class GunGeometry:
    coil_radius_m: float = 0.0003
    wire_radius_m: float = 0.00005
    turns: int = 5
    pitch_m: float = 0.0002
    center_z_m: float = 0.0009
    skirt_m: float = 0.0005
    cavity_reference_m: float = 0.001
    cavity_gap_m: float = 0.0005
    front_wall_m: float = 0.0005
    cavity_radius_m: float = 0.0015
    wehnelt_radius_m: float = 0.004
    wehnelt_aperture_m: float = 0.001
    anode_gap_m: float = 0.012
    anode_radius_m: float = 0.008
    anode_aperture_m: float = 0.0015
    anode_thickness_m: float = 0.001
    post_anode_drift_m: float = 0.003
    vacuum_radius_m: float = 0.010
    bottom_margin_m: float = 0.001
    chamfer_m: float = 0.0001
    tool_overshoot_m: float = 0.0002

    def __post_init__(self):
        for dimension in fields(self):
            convert = integer if dimension.name == "turns" else real64
            value = convert(getattr(self, dimension.name))
            if value <= 0:
                raise ValueError("Geometry dimensions must be finite and positive.")
            object.__setattr__(self, dimension.name, value)
        if self.pitch_m <= 2 * self.wire_radius_m:
            raise ValueError("The filament must have whole, separated turns.")
        if self.center_z_m + self.coil_radius_m + self.wire_radius_m >= (
            self.cavity_reference_m + self.cavity_gap_m
        ):
            raise ValueError("The filament intersects the Wehnelt ceiling.")
        if not (self.wehnelt_aperture_m < self.cavity_radius_m < self.wehnelt_radius_m
                < self.vacuum_radius_m and self.anode_aperture_m < self.anode_radius_m
                < self.vacuum_radius_m):
            raise ValueError("Electrode and vacuum radii are inconsistent.")
        if np.hypot(self.pitch_m * self.turns / 2, self.coil_radius_m) + self.wire_radius_m >= self.cavity_radius_m:
            raise ValueError("The filament intersects the Wehnelt cavity.")

    @property
    def axial_faces_m(self):
        ceiling = self.cavity_reference_m + self.cavity_gap_m
        top = ceiling + self.front_wall_m
        anode = top + self.anode_gap_m
        return -self.skirt_m, ceiling, top, anode, anode + self.anode_thickness_m

    def filament_center_m(self, turns_from_start, *, handedness=1):
        turns_from_start = real64(turns_from_start)
        handedness = integer(handedness)
        if handedness not in (-1, 1):
            raise ValueError("Handedness must be -1 or +1.")
        theta = 2 * pi * turns_from_start - pi * self.turns
        return (self.pitch_m * (turns_from_start - self.turns / 2),
                self.coil_radius_m * cos(theta),
                self.center_z_m + handedness * self.coil_radius_m * sin(theta))


@dataclass(frozen=True)
class ElectronGun:
    geometry: GunGeometry = GunGeometry()
    temperature_k: float = 2700.0
    cathode_v: float = 0.0
    wehnelt_v: float = -0.5
    anode_v: float = 70.0

    def __post_init__(self):
        for name in ("temperature_k", "cathode_v", "wehnelt_v", "anode_v"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.temperature_k <= 0:
            raise ValueError("Emission temperature must be finite and positive.")

    def snapshot(self, stage):
        model = {"stage": stage, "geometry": asdict(self.geometry), "material": "tungsten",
                 "helix_axis": "+x", "handedness": "right", "beam_axis": "+z"}
        if stage in ("electrostatics", "emission"):
            model["potentials_v"] = {"filament": self.cathode_v, "wehnelt": self.wehnelt_v,
                                     "anode": self.anode_v}
            model["vacuum_permittivity_relative"] = 1.0
        if stage == "emission":
            model["emission"] = {"surface": "filament", "direction": "outward",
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
        model = cls(GunGeometry(**data["geometry"]), data.get("emission", {}).get("temperature_k", 2700.0),
                    voltages.get("filament", 0.0), voltages.get("wehnelt", -0.5), voltages.get("anode", 70.0))
        if data != model.snapshot(data["stage"]):
            raise ValueError("Stored gun stage contradicts its construction parameters.")
        return data["stage"], model

    def release(self, count, rng, *, time_s=0.0):
        """Uniform swept lateral area and flux-weighted Maxwellian velocities."""
        count, time_s = integer(count), real64(time_s)
        if count < 0:
            raise ValueError("Release count must be a nonnegative integer.")
        g = self.geometry
        theta = rng.uniform(-pi * g.turns, pi * g.turns, count)
        azimuth = rng.uniform(0, 2 * pi, count)
        slope = g.pitch_m / (2 * pi)
        tangent = np.column_stack((np.full(count, slope), -g.coil_radius_m * np.sin(theta),
                                   g.coil_radius_m * np.cos(theta)))
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        radial = np.column_stack((np.zeros(count), np.cos(theta), np.sin(theta)))
        binormal = np.cross(tangent, radial)
        correction = g.wire_radius_m * g.coil_radius_m / (slope**2 + g.coil_radius_m**2)
        pending = rng.random(count) * (1 + correction) > 1 + correction * np.cos(azimuth)
        while np.any(pending):
            azimuth[pending] = rng.uniform(0, 2 * pi, np.count_nonzero(pending))
            pending[pending] = (
                rng.random(np.count_nonzero(pending)) * (1 + correction)
                > 1 + correction * np.cos(azimuth[pending])
            )
        normal = radial * np.cos(azimuth[:, None]) + binormal * np.sin(azimuth[:, None])
        center = np.column_stack((slope * theta, g.coil_radius_m * np.cos(theta),
                                  g.center_z_m + g.coil_radius_m * np.sin(theta)))
        species = electron()
        thermal_speed = np.sqrt(BOLTZMANN_J_K * self.temperature_k / species.mass_kg)
        speed_normal = thermal_speed * np.sqrt(2 * rng.exponential(size=count))
        tangential = rng.normal(0, thermal_speed, (2, count))
        velocity = (normal * speed_normal[:, None] + tangent * tangential[0, :, None]
                    + np.cross(normal, tangent) * tangential[1, :, None])
        return ParticleRelease(species, np.arange(count), np.ones(count), np.full(count, time_s),
                               center + g.wire_radius_m * normal, velocity)

    def utilization(self, release, outcomes, collected_energy_j, *,
                    usable_energy_window_j=(60 * ELEMENTARY_CHARGE_C, 75 * ELEMENTARY_CHARGE_C)):
        """Use all emitted particles in the denominator, retaining every terminal category."""
        if release.species != electron():
            raise ValueError("Emission must consist of electrons.")
        weights = dict(zip(release.particle_id, release.weight, strict=True))
        if set(weights) != set(outcomes) or any(
            result not in {"back_bombardment", "transmitted", "collected", "lost", "timeout"}
            for result in outcomes.values()
        ):
            raise ValueError("Terminal outcomes must cover the emitted population.")
        collected = {p for p, outcome in outcomes.items() if outcome == "collected"}
        if set(collected_energy_j) != collected or any(
            not np.isfinite(energy) or energy < 0 for energy in collected_energy_j.values()
        ):
            raise ValueError("Collected electrons require finite kinetic energies.")
        low, high = usable_energy_window_j
        if not np.isfinite([low, high]).all() or not 0 <= low <= high:
            raise ValueError("Usable energy window must be finite, ordered and nonnegative.")
        denominator = sum(weights.values())
        usable = {p for p in collected if low <= collected_energy_j[p] <= high}
        return {
            "terminal": dict(outcomes),
            "usable_energy_window_j": (low, high),
            "collection_fraction": sum(weights[p] for p in collected) / denominator if denominator else None,
            "usable_fraction": sum(weights[p] for p in usable) / denominator if denominator else None,
        }
