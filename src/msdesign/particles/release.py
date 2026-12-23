"""Fixed population and birth states on the experiment clock."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
import json
from typing import Literal

import numpy as np

from ..physics.quantities import array64, immutable, integer, real64, vector
from ..physics.species import Species


def id64(value) -> int:
    value = integer(value)
    if not -(1 << 63) <= value < 1 << 63:
        raise ValueError("Particle ID exceeds int64")
    return value


def ids(values):
    if not isinstance(values, np.ndarray):
        values = np.fromiter(map(id64, values), dtype=np.int64)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError("Expected 1D integer particle IDs")
    if values.dtype.kind == "u" and np.any(values > np.iinfo(np.int64).max):
        raise ValueError("Particle ID exceeds int64")
    return immutable(values.astype(np.int64, copy=False))


def numeric(values, shape):
    result = array64(values)
    if result.shape == (0,) and shape[0] == 0:
        result = result.reshape(shape)
    if result.shape != shape:
        raise ValueError(f"Expected finite numeric column of shape {shape}")
    return immutable(result)


@dataclass(frozen=True)
class ParticleRelease:
    """One ordered birth population. Name the cohort when IDs span independent groups."""

    species: Species
    particle_id: np.ndarray
    weight: np.ndarray
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    cohort: str | None = field(default=None, kw_only=True)
    state_kind: Literal["birth", "cloud", "flux", "crossing", "secondary", "resample"] = field(default="birth", kw_only=True)
    role: Literal["population", "reference"] = field(default="population", kw_only=True)
    weight_kind: Literal["relative", "importance", "count", "rate"] = field(default="relative", kw_only=True)
    weight_basis: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.cohort is not None and (type(self.cohort) is not str or not self.cohort.strip()):
            raise ValueError("Population name must be nonempty")
        if type(self.species) is not Species:
            raise TypeError("Release requires Species")
        if type(self.state_kind) is not str or self.state_kind not in ("birth", "cloud", "flux", "crossing", "secondary", "resample"):
            raise ValueError("Specify birth, snapshot, incident flux, crossing, secondary or resample")
        if type(self.role) is not str or self.role not in ("population", "reference"):
            raise ValueError("Specify formal or diagnostic population")
        if type(self.weight_kind) is not str or self.weight_kind not in ("relative", "importance", "count", "rate"):
            raise ValueError("Unknown weight meaning")
        if self.weight_kind != "relative" or self.weight_basis is not None:
            if type(self.weight_basis) is not str or not self.weight_basis.strip():
                raise ValueError("Specify weight correction or calibration basis")
        object.__setattr__(self, "particle_id", ids(self.particle_id))
        count = len(self.particle_id)
        if self._order is not None:
            ordered = self.particle_id[self._order]
            if np.any(ordered[1:] == ordered[:-1]):
                raise ValueError("Parent particle IDs must be unique")
        for column, shape in (("weight", (count,)), ("time_s", (count,)),
                              ("position_m", (count, 3)), ("velocity_m_s", (count, 3))):
            object.__setattr__(self, column, numeric(getattr(self, column), shape))
        if np.any(self.weight < 0):
            raise ValueError("Negative weights")
        if self.state_kind == "cloud" and count and not np.all(self.time_s == self.time_s[0]):
            raise ValueError("Snapshot requires common experiment time")

    def require_population(self):
        if self.role != "population":
            raise ValueError("Diagnostic reference excluded from statistics and control")

    def shifted(self, *, position_m=None, velocity_m_s=None, time_s=None):
        """Uniform paired perturbation. Preserve the ID, original weights and untouched columns."""
        changes = {}
        for name, delta in (("position_m", position_m), ("velocity_m_s", velocity_m_s)):
            if delta is not None:
                changes[name] = getattr(self, name) + vector(delta, 3)
        if time_s is not None:
            changes["time_s"] = self.time_s + real64(time_s)
        return replace(self, **changes)

    def with_species(self, species: Species, *, keep):
        """Matched scan. A fixed energy per absolute charge is a separate experiment."""
        if type(species) is not Species:
            raise TypeError("Specify Species")
        if keep == "velocity":
            return replace(self, species=species)
        ratio = self.species.mass_kg/species.mass_kg
        if keep == "energy_per_charge":
            if not self.species.charge_c or not species.charge_c:
                raise ValueError("Neutral particles have no kinetic energy per charge")
            ratio *= abs(species.charge_c/self.species.charge_c)
        elif keep != "energy":
            raise ValueError("Specify fixed velocity, energy or energy per charge")
        return replace(self, species=species, velocity_m_s=self.velocity_m_s*np.sqrt(ratio))

    def reweighted(self, particle_ids, factors, *, basis):
        """Apply one dimensionless importance factor per original ID, without normalization."""
        self.require_population()
        if type(self.weight_kind) is not str or self.weight_kind not in ("relative", "importance"):
            raise ValueError("Counts and production rates cannot become sampling weights directly")
        rows = self.rows_for(particle_ids, coverage="complete")
        f = array64(factors)
        if f.shape != rows.shape or np.any(f < 0):
            raise ValueError("Specify complete nonnegative particle corrections")
        weights = self.weight.copy()
        weights[rows] *= f
        return replace(self, weight=weights, weight_kind="importance", weight_basis=basis)

    @property
    def description(self):
        """Shared meaning of the columns, including the unit of weight."""
        return dict(cohort=self.cohort, state_kind=self.state_kind, role=self.role,
                    weight_kind=self.weight_kind, weight_basis=self.weight_basis)

    @cached_property
    def _order(self):
        # Already increasing IDs need no index. Never subtract int64 endpoints.
        p = self.particle_id
        return None if np.all(p[1:] > p[:-1]) else immutable(np.argsort(p))

    @cached_property
    def birth_digest(self) -> str:
        """Persistent binding for external row numbers. Ordinary calculations never need it."""
        species = self.species
        header = ("SI-births-v2", self.description, species.kind, species.mass_kg, species.charge_c,
                  len(self.particle_id))
        digest = sha256(json.dumps(header, separators=(",", ":")).encode())
        for column in (self.particle_id, self.weight, self.time_s, self.position_m, self.velocity_m_s):
            digest.update(column.astype(column.dtype.newbyteorder("<"), copy=False))
        return digest.hexdigest()

    def rows_for(self, particle_ids, *, coverage: Literal["events", "subset", "complete"]):
        """Return birth row indices in the order requested, without changing the source."""
        requested = ids(particle_ids)
        if coverage not in ("events", "subset", "complete"):
            raise ValueError("Specify events, unique subset or full population")
        if np.array_equal(requested, self.particle_id):
            return np.arange(len(requested))
        slots = np.searchsorted(self.particle_id, requested, sorter=self._order)
        outside = slots == len(self.particle_id)
        if np.any(outside):
            raise ValueError(f"Unknown population ID {requested[np.argmax(outside)]}")
        rows = slots if self._order is None else self._order[slots]
        mismatch = self.particle_id[rows] != requested
        if np.any(mismatch):
            raise ValueError(f"Unknown population ID {requested[np.argmax(mismatch)]}")
        if coverage != "events" and len(np.unique(rows)) != len(rows):
            raise ValueError("Particle IDs must be unique here")
        if coverage == "complete" and len(rows) != len(self.particle_id):
            missing = np.setdiff1d(self.particle_id, requested, assume_unique=True)
            raise ValueError(f"Incomplete population, missing ID {missing[0]}")
        return rows

    def batch(self, particle_ids):
        """A calculation input in requested order. Keep this release for the denominator."""
        rows = self.rows_for(particle_ids, coverage="subset")
        if len(rows) == len(self.particle_id) and np.all(rows[1:] > rows[:-1]):
            return self
        return replace(self, particle_id=self.particle_id[rows], weight=self.weight[rows],
                       time_s=self.time_s[rows], position_m=self.position_m[rows],
                       velocity_m_s=self.velocity_m_s[rows])

    def require_same_births(self, other):
        """Check the ordered birth rows used by per-particle results."""
        if self is not other:
            self._check_births(other, slice(None), slice(None))

    def matching_rows(self, other, *, particle_ids=None):
        """Rows here in the other release's order, or for explicitly paired individual IDs."""
        if particle_ids is None:
            if self is other or np.array_equal(self.particle_id, other.particle_id):
                self.require_same_births(other)
                return np.arange(len(self.particle_id))
            rows = self.rows_for(other.particle_id, coverage="complete")
            theirs = slice(None)
        else:
            rows = self.rows_for(particle_ids, coverage="subset")
            theirs = other.rows_for(self.particle_id[rows], coverage="subset")
        self._check_births(other, rows, theirs)
        return rows

    def _check_births(self, other, rows, theirs):
        columns = ("particle_id", "weight", "time_s", "position_m", "velocity_m_s")
        if (not isinstance(other, ParticleRelease) or self.description != other.description
                or self.species != other.species
                or any(not np.array_equal(getattr(self, k)[rows], getattr(other, k)[theirs]) for k in columns)):
            raise ValueError("Observation birth population or row order mismatch")


def named_groups(releases):
    """Keep local IDs and species distinct. No implicit summation or independent solves."""
    groups = {}
    for group in releases:
        if type(group) is not ParticleRelease or not group.cohort or group.cohort in groups:
            raise ValueError("Specify unique population names")
        groups[group.cohort] = group
    return groups


def reference_probes(center, *, cohort, particle_ids, offsets_m, energy_changes_j,
                     directions=None, time_offsets_s=None):
    """Independent diagnostics in the center's frame. Directions fix heading, never speed.

    Supply actual direction vectors, not velocity increments. Preserve the exact
    center velocity on unperturbed rows, including a stationary central particle.
    """
    from ..physics.kinematics import kinetic_energy_j, velocity_m_s

    p = ids(particle_ids)
    if len(center.particle_id) != 1 or not cohort or cohort == center.cohort or not len(p):
        raise ValueError("Specify central state and separately named probes")
    offsets, changes = array64(offsets_m), array64(energy_changes_j)
    if offsets.shape != (len(p), 3) or changes.shape != p.shape:
        raise ValueError("Align probe position and energy perturbations")
    v = center.velocity_m_s[0]
    initial = kinetic_energy_j(center.species, v)
    energy = initial + changes
    velocity = np.tile(v, (len(p), 1))
    axes = velocity if directions is None else array64(directions)
    delays = np.zeros(len(p)) if time_offsets_s is None else array64(time_offsets_s)
    if axes.shape != offsets.shape or delays.shape != changes.shape:
        raise ValueError("Align each probe with a direction and clock offset")
    times = center.time_s[0] + delays
    positions = center.position_m + offsets
    if (np.any((delays != 0) & (times == center.time_s[0]))
            or np.any((offsets != 0) & (positions == center.position_m))
            or np.any((changes != 0) & (energy == initial))):
        raise ValueError("The reference scale cannot resolve the requested offset")
    changed = (changes != 0) | np.any(axes != v, axis=1)
    if np.any(changed):
        velocity[changed] = velocity_m_s(center.species, energy[changed], axes[changed])
    return ParticleRelease(center.species, p, np.ones(len(p)), times, positions, velocity,
                           role="reference", cohort=cohort, state_kind=center.state_kind)
