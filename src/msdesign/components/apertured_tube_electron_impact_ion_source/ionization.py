"""SI design and primary-electron collision accounting for the apertured tube."""

from dataclasses import asdict, dataclass, fields
import json
from math import expm1
from pathlib import Path

import numpy as np

from ...particles.release import ParticleRelease
from ...physics.quantities import boolean, integer, real64, vector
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
        object.__setattr__(self, "parent_id", integer(self.parent_id))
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
    overshoot_m: float = 0.0002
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
        if (min(self.overshoot_m, self.collector_backoff_m, self.primary_loss_j, self.release_speed_m_s) <= 0
                or min(self.neutral_density_m3, self.cross_section_m2) < 0):
            raise ValueError("Invalid hole, collector, energy, source or gas parameter.")

    @property
    def initial_energy_j(self):
        return 0.5 * electron().mass_kg * self.release_speed_m_s**2

    @property
    def electrode_spans_m(self):
        return {"cathode": (-self.thickness_m, 0.0),
                "anode": (self.length_m, self.length_m + self.thickness_m)}

    def first_event_probability(self, length_m=None):
        """Ideal straight path with constant gas and continually eligible energy."""
        length = self.length_m if length_m is None else real64(length_m)
        if length < 0:
            raise ValueError("Path length must be finite and nonnegative.")
        return -expm1(-self.neutral_density_m3 * self.cross_section_m2 * length)

    def release(self, count, rng, *, time_s=0.0):
        count, time_s = integer(count), real64(time_s)
        if count < 0:
            raise ValueError("Release count must be a nonnegative integer.")
        radius = self.release_radius_m * np.sqrt(rng.random(count))
        angle = rng.uniform(0, 2 * np.pi, count)
        position = np.column_stack((radius * np.cos(angle), radius * np.sin(angle),
                                    self.release_start_m + self.release_length_m * rng.random(count)))
        velocity = np.zeros((count, 3))
        velocity[:, 2] = self.release_speed_m_s
        return ParticleRelease(electron(), np.arange(count), np.ones(count),
                               np.full(count, time_s), position, velocity)

    def snapshot(self):
        return {
            "parameters": asdict(self),
            "species": asdict(electron()),
            "release_velocity_m_s": [0.0, 0.0, self.release_speed_m_s],
            "initial_energy_j": self.initial_energy_j,
            "selections": {"electrodes": ["cathode", "anode"], "release": "axial_cylinder",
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
        birth = dict(zip(release.particle_id, release.time_s, strict=True))
        weight = dict(zip(release.particle_id, release.weight, strict=True))
        if set(terminal) != set(birth):
            raise ValueError("Terminal outcomes must cover the admission population.")
        if any(outcome not in {"collected", "wall", "backscatter", "timeout", "unknown"}
               for outcome in terminal.values()):
            raise ValueError("Invalid terminal outcome.")
        last_time = {}
        ionizations = []
        all_events = tuple(events)
        for event in all_events:
            if not isinstance(event, IonizationEvent):
                raise TypeError("Expected an IonizationEvent.")
            p = event.parent_id
            before, after = event.energy_before_j, event.energy_after_j
            if (p not in birth or event.time_s < birth[p] or event.time_s <= last_time.get(p, float("-inf"))
                    or min(before, after) < 0):
                raise ValueError("Invalid collision state, parent or time.")
            last_time[p] = event.time_s
            x, y, z = event.position_m
            if (not 0 < z < self.length_m or np.hypot(x, y) >= self.bore_radius_m
                    or not self.neutral_density_m3 or not self.cross_section_m2):
                raise ValueError("Collision requires nonzero gas and cross section inside the tube bore.")
            if event.ionized:
                if before < self.primary_loss_j or abs(before - after - self.primary_loss_j) > self.primary_loss_j * 1e-10:
                    raise ValueError("Ionization violates the threshold or primary energy loss.")
                ionizations.append(event)
            elif after > before:
                raise ValueError("A cold-gas collision cannot increase the primary kinetic energy.")
        total_weight = sum(weight.values())
        ionizing_parents = {event.parent_id for event in ionizations}
        return {
            "collisions": len(all_events),
            "ionizations": len(ionizations),
            "ionizing_parents": len(ionizing_parents),
            "weighted_yield": (sum(weight[event.parent_id] for event in ionizations) / total_weight
                               if total_weight > 0 else None),
            "weighted_ionizing_parent_fraction": (
                sum(weight[p] for p in ionizing_parents) / total_weight if total_weight > 0 else None
            ),
            "extractable_ions": None,
            "events": all_events,
            "terminal": dict(terminal),
        }
