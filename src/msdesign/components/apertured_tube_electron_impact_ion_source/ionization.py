"""SI design and primary-electron collision accounting for the apertured tube."""

from dataclasses import asdict, dataclass, fields

import numpy as np

from ...analysis.population import event_totals
from ...fields.gas import GasField
from ...geometry.shapes import ObservationPlane, cylinder_faces
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.solids import Cylinder, bored
from ...particles.release import ParticleRelease, id64, ids, named_groups
from ...particles.distributions import cylinder
from ...particles.provenance import Production
from ...particles.sampling import uniforms
from ...physics.collisions.scattering import ion_pair
from ...physics.gas import Gas, first_event_probability
from ...physics.kinematics import velocity_m_s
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
        return first_event_probability(self.neutral_density_m3, self.cross_section_m2, length)

    def gas_field(self, target, *, temperature_k, placement=Placement(), instance="tube"):
        """Only the prescribed bore. Exterior conditions belong to the caller."""
        base = ObservationPlane.axial("bore", 0., radius_m=self.bore_radius_m).placed(placement, instance=instance)
        gas = Gas(target, self.neutral_density_m3, temperature_k)
        return GasField.uniform((gas,), faces=cylinder_faces(base, self.length_m), zone=instance)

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

    def snapshot(self):
        return {
            "parameters": asdict(self),
            "species": asdict(electron()),
            "release_velocity_m_s": [0.0, 0.0, self.release_speed_m_s],
            "initial_energy_j": self.initial_energy_j,
            "selections": {"electrodes": [e.body.name for e in self.electrodes], "release": "axial_cylinder",
                           "collision_region": "bore", "collector": "axial_capture_plane"},
            "process": {"primary": True, "secondary_electron": False, "ionized_particle": False,
                        "count_collisions": True, "count_ionizations": True},
        }

    @classmethod
    def from_snapshot(cls, data):
        model = cls(**data["parameters"])
        if data != model.snapshot():
            raise ValueError("Stored tube settings contradict the primary-electron design.")
        return model

    def _checked_events(self, release, events):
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
        return all_events, ionizing_rows

    def cold_products(self, release, events, *, scope, ion_species, threshold_j,
                      incoming_direction, outgoing_direction, electron_cm_direction):
        """One ion and electron per specified ionization, stationary target, no excitation.
        The model takes measured or prescribed directions, never infers them from a count.
        """
        events, parent_rows = self._checked_events(release, events)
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

    def summarize(self, release, events, terminal):
        """Count primary energy losses. Ion transport still requires actual products and a trace."""
        all_events, ionizing_rows = self._checked_events(release, events)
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
