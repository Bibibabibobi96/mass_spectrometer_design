"""SI design and primary-electron collision accounting for the apertured tube."""

from dataclasses import asdict, dataclass, fields

import numpy as np

from ...analysis.population import event_totals
from ...fields.drive import StaticDrive
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...particles.release import ParticleRelease, id64, ids, named_groups
from ...particles.distributions import cylinder
from ...particles.provenance import Production
from ...particles.sampling import uniforms
from ...physics.collisions.scattering import ion_pair
from ...physics.gas import first_event_probability
from ...physics.kinematics import kinetic_energy_j, velocity_m_s
from ...physics.quantities import boolean, real64, vector
from ...physics.species import ELEMENTARY_CHARGE_C, electron
from .geometry import AperturedTubeSource


@dataclass(frozen=True)
class IonizationEvent:
    parent_id: int
    time_s: float
    position_m: tuple[float, float, float]
    energy_before_j: float
    energy_after_j: float
    ionized: bool
    event_id: int | None = None

    def __post_init__(self):
        if self.event_id is not None:
            object.__setattr__(self, "event_id", id64(self.event_id))
        object.__setattr__(self, "parent_id", id64(self.parent_id))
        object.__setattr__(self, "position_m", vector(self.position_m, 3))
        for name in ("time_s", "energy_before_j", "energy_after_j"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        object.__setattr__(self, "ionized", boolean(self.ionized))


@dataclass(frozen=True)
class VolumeSource:
    release_radius_m: float
    release_length_m: float
    release_start_m: float
    release_speed_m_s: float

    def __post_init__(self):
        for f in fields(self):
            value = real64(getattr(self, f.name))
            if value <= 0:
                raise ValueError("Test source requires positive dimensions, offset and speed")
            object.__setattr__(self, f.name, value)

    @property
    def initial_energy_j(self):
        return kinetic_energy_j(electron(), self.release_speed_m_s)

    def release(self, particle_ids, *, seed, sample_group, time_s=0.0, cohort=None):
        particle_ids, time_s = ids(particle_ids), real64(time_s)
        count = len(particle_ids)
        draws = uniforms(particle_ids, 3, seed=seed, sample_group=sample_group, process="tube_release")
        position = cylinder(draws, self.release_radius_m, self.release_length_m)
        position[:, 2] += self.release_start_m + self.release_length_m/2
        velocity = np.zeros((count, 3))
        velocity[:, 2] = self.release_speed_m_s
        return ParticleRelease(electron(), particle_ids, np.ones(count),
                               np.full(count, time_s), position, velocity, cohort=cohort)


@dataclass(frozen=True)
class ConstantLoss:
    cross_section_m2: float
    primary_loss_j: float

    def __post_init__(self):
        object.__setattr__(self, "cross_section_m2", real64(self.cross_section_m2))
        object.__setattr__(self, "primary_loss_j", real64(self.primary_loss_j))
        if self.cross_section_m2 < 0 or self.primary_loss_j <= 0:
            raise ValueError("Invalid cross section or primary loss")


@dataclass(frozen=True)
class PrimaryStudy:
    """Prescribed primary-loss experiment. No local source is required for supplied electrons."""
    geometry: AperturedTubeSource
    model: ConstantLoss
    neutral_density_m3: float
    cathode_v: float
    anode_v: float
    collector_backoff_m: float
    source: VolumeSource | None = None

    def __post_init__(self):
        for key in ("neutral_density_m3", "cathode_v", "anode_v", "collector_backoff_m"):
            object.__setattr__(self, key, real64(getattr(self, key)))
        if self.neutral_density_m3 < 0 or not 0 < self.collector_backoff_m < self.geometry.length_m:
            raise ValueError("Invalid gas density or collector position")
        src = self.source
        if src is not None and (src.release_radius_m >= self.geometry.aperture_radius_m
                                or src.release_start_m + src.release_length_m >= self.collector.z_m):
            raise ValueError("Test source must lie inside the bore before the collector")

    @property
    def collector(self):
        return ObservationPlane.axial("collector", self.geometry.length_m - self.collector_backoff_m,
                                      radius_m=self.geometry.bore_radius_m)

    def channels(self, instance):
        return {(instance, "cathode"): StaticDrive(self.cathode_v), (instance, "anode"): StaticDrive(self.anode_v)}

    def first_event_probability(self, length_m=None):
        """Straight path with constant gas and continually eligible energy."""
        length = self.geometry.length_m if length_m is None else real64(length_m)
        return first_event_probability(self.neutral_density_m3, self.model.cross_section_m2, length)

    def snapshot(self):
        if self.source is None:
            raise ValueError("Standalone snapshot requires an explicit test source")
        return {
            "parameters": asdict(self),
            "species": asdict(electron()),
            "release_velocity_m_s": [0.0, 0.0, self.source.release_speed_m_s],
            "initial_energy_j": self.source.initial_energy_j,
            "selections": {"electrodes": [e.body.name for e in self.geometry.electrodes], "release": "axial_cylinder",
                           "collision_region": "bore", "collector": "axial_capture_plane"},
            "process": {"primary": True, "secondary_electron": False, "ionized_particle": False,
                        "count_collisions": True, "count_ionizations": True},
        }

    @classmethod
    def from_snapshot(cls, data):
        params = dict(data["parameters"])
        study = cls(geometry=AperturedTubeSource(**params.pop("geometry")), model=ConstantLoss(**params.pop("model")),
                    source=VolumeSource(**params.pop("source")), **params)
        if data != study.snapshot():
            raise ValueError("Stored tube settings contradict the primary-electron experiment")
        return study

    def _checked_events(self, release, events, placement):
        release.require_population()
        if release.species != electron():
            raise ValueError("The admission population must contain electrons.")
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
            x, y, z = placement.local_position(event.position_m)
            if (not 0 < z < self.geometry.length_m or np.hypot(x, y) >= self.geometry.bore_radius_m
                    or not self.neutral_density_m3 or not self.model.cross_section_m2):
                raise ValueError("Collision requires nonzero gas and cross section inside the tube bore.")
            if event.ionized:
                loss = self.model.primary_loss_j
                if before < loss or abs(before - after - loss) > loss * 1e-10:
                    raise ValueError("Ionization violates the threshold or primary energy loss.")
                ionizing_rows.append(row)
            elif after > before:
                raise ValueError("A cold-gas collision cannot increase the primary kinetic energy.")
        return all_events, ionizing_rows

    def cold_products(self, release, events, *, scope, ion_species, threshold_j,
                      incoming_direction, outgoing_direction, electron_cm_direction, placement=Placement()):
        """One ion and electron per specified ionization, stationary target, no excitation.
        The model takes measured or prescribed directions, never infers them from a count.
        """
        events, parent_rows = self._checked_events(release, events, placement)
        threshold = real64(threshold_j)
        if not release.cohort or not isinstance(scope, str) or not scope.strip():
            raise ValueError("Secondary births require population and event scope")
        if (len(events) != len(parent_rows) or not events or any(e.event_id is None for e in events)
                or ion_species.kind != "ion" or ion_species.charge_c != ELEMENTARY_CHARGE_C or threshold <= 0):
            raise ValueError("Specify named ionization event, singly positive ion and positive threshold")
        e0 = np.array([e.energy_before_j for e in events])
        e1 = np.array([e.energy_after_j for e in events])
        me = release.species.mass_kg
        before = velocity_m_s(release.species, e0, incoming_direction)
        after = velocity_m_s(release.species, e1, outgoing_direction)
        vi, ve = ion_pair(ion_species, me*(before-after), e0-e1-threshold, electron_cm_direction)
        numbers = ids(e.event_id for e in events)
        common = dict(state_kind="secondary", particle_id=numbers, weight=release.weight[parent_rows],
                      time_s=[e.time_s for e in events], position_m=[e.position_m for e in events],
                      weight_kind=release.weight_kind, weight_basis=release.weight_basis)
        ions = ParticleRelease(ion_species, velocity_m_s=vi, cohort=scope+"/ion", **common)
        electrons = ParticleRelease(release.species, velocity_m_s=ve, cohort=scope+"/electron", **common)
        model = f"stationary-target-ionization-v1/{threshold!r}J"
        links = tuple(Production((scope, e.event_id), model, e.time_s,
                                 e.position_m, ((release.cohort, e.parent_id),),
                                 ((ions.cohort, e.event_id), (electrons.cohort, e.event_id))) for e in events)
        named_groups((release, ions, electrons))
        return ions, electrons, links

    def summarize(self, release, events, terminal, *, placement=Placement()):
        """Count primary energy losses. Ion transport still requires actual products and a trace."""
        all_events, ionizing_rows = self._checked_events(release, events, placement)
        release.rows_for(terminal, coverage="complete")
        if any(outcome not in {"collected", "wall", "backscatter", "timeout", "unknown"}
               for outcome in terminal.values()):
            raise ValueError("Invalid terminal outcome.")
        totals = event_totals(release, parent_rows=ionizing_rows)
        return {
            "collisions": len(all_events),
            "population": totals.population,
            "ionizations": totals.events.count,
            "ionizing_parents": totals.parents.count,
            "weighted_yield": totals.event_yield,
            "weighted_ionizing_parent_fraction": totals.parent_fraction,
            "extractable_ions": None,
            "events": all_events,
            "terminal": dict(terminal),
        }


def example_tube():
    return PrimaryStudy(AperturedTubeSource(), ConstantLoss(2e-20, 15*ELEMENTARY_CHARGE_C),
                        neutral_density_m3=1e19, cathode_v=0., anode_v=70., collector_backoff_m=.001,
                        source=VolumeSource(.001, .001, .0005, 10000.))
