"""Statistical copies and physical production are distinct relations between named groups."""

from dataclasses import dataclass, replace
from graphlib import TopologicalSorter

import numpy as np

from ..physics.quantities import array64, integer, real64, vector
from .release import ParticleRelease, id64, ids, named_groups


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
        keys = ids(self.original_ids)
        object.__setattr__(self, "original_ids", keys)
        rows = g.rows_for(keys, coverage="events")
        if (copy.state_kind != "resample" or copy.species != g.species
                or copy.weight_kind != "relative" or np.any(copy.weight != 1)
                or np.any(g.weight[rows] <= 0)
                or any(not np.array_equal(getattr(g, k)[rows], getattr(copy, k))
                       for k in ("time_s", "position_m", "velocity_m_s"))):
            raise ValueError("重抽样须保持原粒子的完整联合状态")


def resample_rows(source, u, *, cohort, particle_ids):
    """Weighted sampling with replacement in ID order. Keep the entire joint state."""
    from .distributions import discrete_indices

    source.require_population()
    if not source.cohort or not cohort or cohort == source.cohort:
        raise ValueError("重抽样须保留原母群并另命名新样本")
    points, children = array64(u), ids(particle_ids)
    if points.shape != children.shape:
        raise ValueError("每个新样本须有一个分位数")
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
        raise ValueError("须指定来源范围")
    return name, id64(number)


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
            raise ValueError("产生事件缺少物理模型依据")
        for field in ("parents", "products"):
            keys = tuple(map(_key, getattr(self, field)))
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("参与者或产物缺失或重复")
            object.__setattr__(self, field, keys)
        if set(self.parents).intersection(self.products):
            raise ValueError("产物须有新的身份")


def validate_production(releases, events):
    """Validate a closed collection and return product → direct production event."""
    groups = named_groups(releases)
    events = tuple(events)
    referenced = {}
    for e in events:
        for name, pid in e.parents + e.products:
            if name not in groups:
                raise ValueError("产生事件引用未知母群")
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
            raise ValueError("产生事件重复")
        seen.add(e.event)
        same_time = []
        for name, pid in e.parents:
            born = groups[name].time_s[rows[name][pid]]
            if born > e.time_s:
                raise ValueError("参与粒子尚未出生")
            if born == e.time_s:
                same_time.append((name, pid))
        for name, pid in e.products:
            g, i = groups[name], rows[name][pid]
            if (g.state_kind != "secondary" or g.time_s[i] != e.time_s
                    or not np.array_equal(g.position_m[i], e.position_m)):
                raise ValueError("次级出生须对应真实产生时空")
            if (name, pid) in created:
                raise ValueError("同一产物不能重复产生")
            created[name, pid] = e
            if same_time:
                simultaneous.add((name, pid), *same_time)
    simultaneous.prepare()
    if len(created) != sum(len(g.particle_id) for g in groups.values() if g.state_kind == "secondary"):
        raise ValueError("次级粒子缺失产生依据")
    return created


def require_yield(releases, events, *, model, event_counts, product_species, capacity):
    """Audit one fixed-stoichiometry, single-parent channel against independent counts."""
    groups = named_groups(releases)
    events = tuple(events)
    validate_production(groups.values(), events)
    slots, species = integer(capacity), tuple(product_species)
    counts = {_key(parent): integer(n) for parent, n in event_counts.items()}
    if not species or not counts or slots < 0 or any(n < 0 for n in counts.values()):
        raise ValueError("须指定逐母事件计数、产物物种顺序及实际容量")
    parents = {}
    for name, pid in counts:
        parents.setdefault(name, []).append(pid)
    for name, ids in parents.items():
        if name not in groups:
            raise ValueError("事件计数引用未知母群")
        groups[name].rows_for(ids, coverage="complete")
    needed = sum(counts.values()) * len(species)
    if needed > slots:
        raise ValueError(f"产物容量不足，需要 {needed}，实际 {slots}")
    for e in events:
        if e.model != model:
            continue
        if len(e.parents) != 1 or e.parents[0] not in counts:
            raise ValueError("产物缺少独立的直接母粒子计数")
        if tuple(groups[name].species for name, _ in e.products) != species:
            raise ValueError("实际产物物种或数量与指定反应不符")
        counts[e.parents[0]] -= 1
    if any(counts.values()):
        raise ValueError("实际产生与逐母事件计数不符")
    return needed


def primary_keys(releases, events, *, products):
    """Trace selected products through one-parent events. No implicit charge sharing."""
    created = validate_production(releases, events)
    keys = tuple(map(_key, products))
    if len(set(keys)) != len(keys) or any(k not in created for k in keys):
        raise ValueError("须指定唯一的实际产物")
    roots = {}
    for key in keys:
        parent, path = key, []
        while parent in created and parent not in roots:
            path.append(parent)
            parents = created[parent].parents
            if len(parents) != 1:
                raise ValueError("多个反应物不能自动归给同一个原始粒子")
            parent, = parents
        root = roots.get(parent, parent)
        for k in path:
            roots[k] = root
    return tuple(roots[k] for k in keys)
