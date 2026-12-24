"""Statistical copies and physical production are distinct relations between named groups."""

from dataclasses import dataclass, replace
from graphlib import TopologicalSorter

import numpy as np

from ..physics.quantities import array64, int64, integer, integers64, real64, vector
from .release import ParticleRelease, named_groups


@dataclass(frozen=True)
class Resampling:
    original: ParticleRelease
    sample: ParticleRelease
    original_ids: np.ndarray

    def __post_init__(self):
        g, copy = self.original, self.sample
        g.require_population()
        copy.require_population()
        named_groups((g, copy))
        keys = integers64(self.original_ids)
        object.__setattr__(self, "original_ids", keys)
        rows = g.rows_for(keys, coverage="events")
        if (copy.state_kind != "resample" or copy.species != g.species
                or copy.weight_kind != "relative" or np.any(copy.weight != 1)
                or np.any(g.weight[rows] <= 0)
                or any(not np.array_equal(getattr(g, k)[rows], getattr(copy, k))
                       for k in ("time_s", "position_m", "velocity_m_s"))):
            raise ValueError("Resampling must preserve complete joint states")


def resample_rows(source, u, *, cohort, particle_ids):
    """Weighted sampling with replacement in ID order. Keep the entire joint state."""
    from .distributions import discrete_indices

    source.require_population()
    if not source.cohort or not cohort or cohort == source.cohort:
        raise ValueError("Retain original population and name resample separately")
    points, children = array64(u), integers64(particle_ids)
    if points.shape != children.shape:
        raise ValueError("Specify one quantile per new sample")
    order = source._order
    values = source.weight if order is None else source.weight[order]
    rows = discrete_indices(points, values)
    if order is not None:
        rows = order[rows]
    sample = replace(source, cohort=cohort, particle_id=children, weight=np.ones(len(rows)),
                     weight_kind="relative", weight_basis=None, state_kind="resample",
                     time_s=source.time_s[rows], position_m=source.position_m[rows],
                     velocity_m_s=source.velocity_m_s[rows])
    return Resampling(source, sample, source.particle_id[rows])


# A group plus its local int64 number identifies a particle or an event within one result.
Key = tuple[str, int]


def _key(value):
    name, number = value
    if type(name) is not str or not name.strip():
        raise ValueError("Specify source scope")
    return name, int64(number)


@dataclass(frozen=True)
class Production:
    event: Key
    model: str
    time_s: float
    position_m: tuple[float, float, float]
    parents: tuple[Key, ...]
    products: tuple[Key, ...]

    def __post_init__(self):
        object.__setattr__(self, "event", _key(self.event))
        object.__setattr__(self, "time_s", real64(self.time_s))
        object.__setattr__(self, "position_m", vector(self.position_m, 3))
        if type(self.model) is not str or not self.model.strip():
            raise ValueError("Missing physical model for production event")
        for field in ("parents", "products"):
            keys = tuple(map(_key, getattr(self, field)))
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("Missing or duplicate participant or product")
            object.__setattr__(self, field, keys)
        if set(self.parents).intersection(self.products):
            raise ValueError("Products require new identities")


def validate_production(releases, events):
    """Validate a closed collection and return product → direct production event."""
    groups = named_groups(releases)
    events = tuple(events)
    referenced = {}
    for e in events:
        for name, pid in e.parents + e.products:
            if name not in groups:
                raise ValueError("Unknown production population")
            referenced.setdefault(name, set()).add(pid)
    rows = {}
    for name, numbers in referenced.items():
        group = groups[name]
        group.require_population()
        rows[name] = dict(zip(numbers, group.rows_for(numbers, coverage="subset"), strict=True))
    seen, created = set(), {}
    simultaneous = TopologicalSorter()
    for e in events:
        if e.event in seen:
            raise ValueError("Duplicate production event")
        seen.add(e.event)
        same_time = []
        for name, pid in e.parents:
            born = groups[name].time_s[rows[name][pid]]
            if born > e.time_s:
                raise ValueError("Participant not yet born")
            if born == e.time_s:
                same_time.append((name, pid))
        for name, pid in e.products:
            g, i = groups[name], rows[name][pid]
            if (g.state_kind != "secondary" or g.time_s[i] != e.time_s
                    or not np.array_equal(g.position_m[i], e.position_m)):
                raise ValueError("Secondary birth must match production time and position")
            if (name, pid) in created:
                raise ValueError("Product created twice")
            created[name, pid] = e
            if same_time:
                simultaneous.add((name, pid), *same_time)
    simultaneous.prepare()
    if len(created) != sum(len(g.particle_id) for g in groups.values() if g.state_kind == "secondary"):
        raise ValueError("Missing secondary production evidence")
    return created


def require_yield(releases, events, *, model, event_counts, product_species, capacity):
    """Audit one fixed-stoichiometry, single-parent channel against independent counts."""
    groups = named_groups(releases)
    events = tuple(events)
    validate_production(groups.values(), events)
    slots, species = integer(capacity), tuple(product_species)
    counts = {_key(parent): integer(n) for parent, n in event_counts.items()}
    if not species or not counts or slots < 0 or any(n < 0 for n in counts.values()):
        raise ValueError("Specify per-parent counts, ordered product species and capacity")
    parents = {}
    for name, pid in counts:
        parents.setdefault(name, []).append(pid)
    for name, ids in parents.items():
        if name not in groups:
            raise ValueError("Unknown population in event count")
        groups[name].rows_for(ids, coverage="complete")
    needed = sum(counts.values()) * len(species)
    if needed > slots:
        raise ValueError(f"Insufficient product capacity, need {needed}, got {slots}")
    for e in events:
        if e.model != model:
            continue
        if len(e.parents) != 1 or e.parents[0] not in counts:
            raise ValueError("Missing independent direct parent count")
        if tuple(groups[name].species for name, _ in e.products) != species:
            raise ValueError("Product species or count differs from reaction")
        counts[e.parents[0]] -= 1
    if any(counts.values()):
        raise ValueError("Production differs from per-parent event count")
    return needed


def primary_keys(releases, events, *, products):
    """Trace selected products through one-parent events. No implicit charge sharing."""
    created = validate_production(releases, events)
    keys = tuple(map(_key, products))
    if len(set(keys)) != len(keys) or any(k not in created for k in keys):
        raise ValueError("Specify unique actual product")
    roots = {}
    for key in keys:
        parent, path = key, []
        while parent in created and parent not in roots:
            path.append(parent)
            parents = created[parent].parents
            if len(parents) != 1:
                raise ValueError("Multiple reactants cannot imply one original particle")
            parent, = parents
        root = roots.get(parent, parent)
        for k in path:
            roots[k] = root
    return tuple(roots[k] for k in keys)
