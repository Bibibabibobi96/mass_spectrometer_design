"""SI design and primary-electron collision accounting for the apertured tube."""

from dataclasses import asdict, dataclass, fields
import json
from math import expm1
from pathlib import Path

import numpy as np

from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.solids import Cylinder, bored
from ...particles.release import ParticleRelease, id64, ids
from ...particles.sampling import particle_rngs
from ...physics.quantities import boolean, real64, vector
from ...physics.species import ELEMENTARY_CHARGE_C, electron


@dataclass(frozen=True)
class IonizationEvent:
    parent_id: int
    time_s: float
    position_m: tuple[float, float, float]
    energy_before_j: float
    energy_after_j: float
    ionized: bool

    def __post_init__(self):
        object.__setattr__(self, "parent_id", id64(self.parent_id))
        object.__setattr__(self, "position_m", vector(self.position_m, 3))
        for name in ("time_s", "energy_before_j", "energy_after_j"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        object.__setattr__(self, "ionized", boolean(self.ionized))


@dataclass(frozen=True)
class AperturedTube:
    length_m: float = 0.1
    bore_radius_m: float = 0.005
    thickness_m: float = 0.001
    aperture_radius_m: float = 0.002
    release_radius_m: float = 0.001
    release_length_m: float = 0.001
    release_start_m: float = 0.0005
    collector_backoff_m: float = 0.001
    cathode_v: float = 0.0
    anode_v: float = 70.0
    neutral_density_m3: float = 1e19
    cross_section_m2: float = 2e-20
    primary_loss_j: float = 15 * ELEMENTARY_CHARGE_C
    release_speed_m_s: float = 10000.0

    def __post_init__(self):
        for parameter in fields(self):
            object.__setattr__(self, parameter.name, real64(getattr(self, parameter.name)))
        if not (0 < self.release_radius_m < self.aperture_radius_m < self.bore_radius_m
                and 0 < self.thickness_m < self.length_m
                and 0 < self.release_start_m < self.release_start_m + self.release_length_m
                < self.length_m - self.collector_backoff_m):
            raise ValueError("Aperture, release volume or tube dimensions are inconsistent.")
        if (min(self.collector_backoff_m, self.primary_loss_j, self.release_speed_m_s) <= 0
                or min(self.neutral_density_m3, self.cross_section_m2) < 0):
            raise ValueError("Invalid hole, collector, energy, source or gas parameter.")

    @property
    def initial_energy_j(self):
        return 0.5 * electron().mass_kg * self.release_speed_m_s**2

    @property
    def electrodes(self):
        plate = bored(Cylinder(self.bore_radius_m, self.thickness_m),
                      Cylinder(self.aperture_radius_m, self.thickness_m))
        return tuple(Electrode(Body(name, plate, Placement(translation_m=(0., 0., z))), name)
                     for name, z in (("cathode", -self.thickness_m), ("anode", self.length_m)))

    def first_event_probability(self, length_m=None):
        """Ideal straight path with constant gas and continually eligible energy."""
        length = self.length_m if length_m is None else real64(length_m)
        if length < 0:
            raise ValueError("Path length must be finite and nonnegative.")
        return -expm1(-self.neutral_density_m3 * self.cross_section_m2 * length)

    def release(self, particle_ids, *, seed, sample_group, time_s=0.0, cohort=None):
        particle_ids, time_s = ids(particle_ids), real64(time_s)
        count = len(particle_ids)
        draws = np.empty((count, 3))
        streams = particle_rngs(seed, particle_ids, "tube_release", sample_group=sample_group)
        for row, rng in enumerate(streams):
            draws[row] = rng.random(3)
        radius = self.release_radius_m * np.sqrt(draws[:, 0])
        angle = 2 * np.pi * draws[:, 1]
        position = np.column_stack((radius * np.cos(angle), radius * np.sin(angle),
                                    self.release_start_m + self.release_length_m * draws[:, 2]))
        velocity = np.zeros((count, 3))
        velocity[:, 2] = self.release_speed_m_s
        return ParticleRelease(electron(), particle_ids, np.ones(count),
                               np.full(count, time_s), position, velocity, cohort=cohort)

    def snapshot(self):
        return {
            "parameters": asdict(self),
            "species": asdict(electron()),
            "release_velocity_m_s": [0.0, 0.0, self.release_speed_m_s],
            "initial_energy_j": self.initial_energy_j,
            "selections": {"electrodes": [e.body.name for e in self.electrodes], "release": "axial_cylinder",
                           "collision_region": "bore", "collector": "axial_capture_plane"},
            "process": {"primary": True, "secondary_electron": False, "ionized_particle": False,
                        "count_collisions": True, "count_ionizations": True,
                        "legacy_collision_method": "NullCollisionMethodColdGasApproximation"},
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.snapshot(), allow_nan=False, indent=2), encoding="utf-8")

    @classmethod
    def reopen(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(**data["parameters"])
        if data != model.snapshot():
            raise ValueError("Stored tube settings contradict the primary-electron design.")
        return model

    def summarize(self, release, events, terminal):
        """Check events in the prescribed bore and count over original admitted electrons.

        The model tracks primary energy loss and supplies no extracted-ion trajectories.
        """
        if release.species != electron():
            raise ValueError("The admission population must contain electrons.")
        release.rows_for(terminal, coverage="complete")
        if any(outcome not in {"collected", "wall", "backscatter", "timeout", "unknown"}
               for outcome in terminal.values()):
            raise ValueError("Invalid terminal outcome.")
        last_time = {}
        ionizing_rows = []
        all_events = tuple(events)
        if any(not isinstance(event, IonizationEvent) for event in all_events):
            raise TypeError("Expected an IonizationEvent.")
        rows = release.rows_for((event.parent_id for event in all_events), coverage="events")
        for event, row in zip(all_events, rows, strict=True):
            before, after = event.energy_before_j, event.energy_after_j
            if (event.time_s < release.time_s[row] or event.time_s <= last_time.get(row, float("-inf"))
                    or min(before, after) < 0):
                raise ValueError("Invalid collision state, parent or time.")
            last_time[row] = event.time_s
            x, y, z = event.position_m
            if (not 0 < z < self.length_m or np.hypot(x, y) >= self.bore_radius_m
                    or not self.neutral_density_m3 or not self.cross_section_m2):
                raise ValueError("Collision requires nonzero gas and cross section inside the tube bore.")
            if event.ionized:
                if before < self.primary_loss_j or abs(before - after - self.primary_loss_j) > self.primary_loss_j * 1e-10:
                    raise ValueError("Ionization violates the threshold or primary energy loss.")
                ionizing_rows.append(row)
            elif after > before:
                raise ValueError("A cold-gas collision cannot increase the primary kinetic energy.")
        total_weight = float(release.weight.sum())
        ionizing_parents = np.unique(np.asarray(ionizing_rows, dtype=np.intp))
        return {
            "collisions": len(all_events),
            "ionizations": len(ionizing_rows),
            "ionizing_parents": len(ionizing_parents),
            "weighted_yield": (float(release.weight[ionizing_rows].sum()) / total_weight
                               if total_weight > 0 else None),
            "weighted_ionizing_parent_fraction": (
                float(release.weight[ionizing_parents].sum()) / total_weight if total_weight > 0 else None
            ),
            "extractable_ions": None,
            "events": all_events,
            "terminal": dict(terminal),
        }
