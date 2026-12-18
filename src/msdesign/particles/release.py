"""保存固定母群及实验时钟上的粒子出生状态。"""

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
        raise ValueError("粒子 ID 超出 int64")
    return value


def ids(values):
    if not isinstance(values, np.ndarray):
        values = np.fromiter(map(id64, values), dtype=np.int64)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError("粒子 ID 须为一维整数列")
    if values.dtype.kind == "u" and np.any(values > np.iinfo(np.int64).max):
        raise ValueError("粒子 ID 超出 int64")
    return immutable(values.astype(np.int64, copy=False))


def numeric(values, shape):
    result = array64(values)
    if result.shape == (0,) and shape[0] == 0:
        result = result.reshape(shape)
    if result.shape != shape:
        raise ValueError(f"列须为有限数值且形状为 {shape}")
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
            raise ValueError("母群名称须为非空字符串")
        if type(self.species) is not Species:
            raise TypeError("一次释放须传入公共物种值 Species")
        if type(self.state_kind) is not str or self.state_kind not in ("birth", "cloud", "flux", "crossing", "secondary", "resample"):
            raise ValueError("须明确出生、空间快照、入射流、穿面、次级来源或重抽样")
        if type(self.role) is not str or self.role not in ("population", "reference"):
            raise ValueError("母群用途须为正式样本或诊断参考")
        if type(self.weight_kind) is not str or self.weight_kind not in ("relative", "importance", "count", "rate"):
            raise ValueError("权重含义不明")
        if self.weight_kind != "relative" or self.weight_basis is not None:
            if type(self.weight_basis) is not str or not self.weight_basis.strip():
                raise ValueError("须说明权重修正或标定依据")
        object.__setattr__(self, "particle_id", ids(self.particle_id))
        count = len(self.particle_id)
        if self._order is not None:
            ordered = self.particle_id[self._order]
            if np.any(ordered[1:] == ordered[:-1]):
                raise ValueError("母粒子 ID 必须唯一")
        for column, shape in (("weight", (count,)), ("time_s", (count,)),
                              ("position_m", (count, 3)), ("velocity_m_s", (count, 3))):
            object.__setattr__(self, column, numeric(getattr(self, column), shape))
        if np.any(self.weight < 0):
            raise ValueError("权重不能为负")
        if self.state_kind == "cloud" and count and not np.all(self.time_s == self.time_s[0]):
            raise ValueError("空间快照须在同一实验时刻")

    def require_population(self):
        if self.role != "population":
            raise ValueError("诊断参考粒子不能参与正式统计或控制")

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
            raise TypeError("须指定公共物种")
        if keep == "velocity":
            return replace(self, species=species)
        ratio = self.species.mass_kg/species.mass_kg
        if keep == "energy_per_charge":
            if not self.species.charge_c or not species.charge_c:
                raise ValueError("中性粒子没有单位电荷动能")
            ratio *= abs(species.charge_c/self.species.charge_c)
        elif keep != "energy":
            raise ValueError("须明确保持速度、动能或单位电荷动能")
        return replace(self, species=species, velocity_m_s=self.velocity_m_s*np.sqrt(ratio))

    def reweighted(self, particle_ids, factors, *, basis):
        """Apply one dimensionless importance factor per original ID, without normalization."""
        self.require_population()
        if type(self.weight_kind) is not str or self.weight_kind not in ("relative", "importance"):
            raise ValueError("计数和产生率不能直接改作抽样权重")
        rows = self.rows_for(particle_ids, coverage="complete")
        f = array64(factors)
        if f.shape != rows.shape or np.any(f < 0):
            raise ValueError("逐粒子修正因子须完整且非负")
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
            raise ValueError("须指定事件、唯一子集或完整母群")
        if np.array_equal(requested, self.particle_id):
            return np.arange(len(requested))
        slots = np.searchsorted(self.particle_id, requested, sorter=self._order)
        outside = slots == len(self.particle_id)
        if np.any(outside):
            raise ValueError(f"母群中没有 ID {requested[np.argmax(outside)]}")
        rows = slots if self._order is None else self._order[slots]
        mismatch = self.particle_id[rows] != requested
        if np.any(mismatch):
            raise ValueError(f"母群中没有 ID {requested[np.argmax(mismatch)]}")
        if coverage != "events" and len(np.unique(rows)) != len(rows):
            raise ValueError("每个粒子 ID 在这里必须唯一")
        if coverage == "complete" and len(rows) != len(self.particle_id):
            missing = np.setdiff1d(self.particle_id, requested, assume_unique=True)
            raise ValueError(f"母群覆盖不完整，缺少 ID {missing[0]}")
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
        if self is other:
            return
        columns = ("particle_id", "weight", "time_s", "position_m", "velocity_m_s")
        if (not isinstance(other, ParticleRelease) or self.description != other.description
                or self.species != other.species
                or any(not np.array_equal(getattr(self, k), getattr(other, k)) for k in columns)):
            raise ValueError("观测与请求的出生母群或行序不符")


def named_groups(releases):
    """Keep local IDs and species distinct. No implicit summation or independent solves."""
    groups = {}
    for group in releases:
        if type(group) is not ParticleRelease or not group.cohort or group.cohort in groups:
            raise ValueError("多群须分别指定唯一母群名")
        groups[group.cohort] = group
    return groups


def reference_probes(center, *, cohort, particle_ids, offsets_m, energy_changes_j):
    """Local position and kinetic energy probes with the central direction and clock."""
    from ..physics.kinematics import velocity_m_s

    p = ids(particle_ids)
    if len(center.particle_id) != 1 or not cohort or cohort == center.cohort or not len(p):
        raise ValueError("参考探针须给一个中心态和独立命名的探针组")
    offsets, changes = array64(offsets_m), array64(energy_changes_j)
    if offsets.shape != (len(p), 3) or changes.shape != p.shape:
        raise ValueError("逐探针位置与动能扰动须对应")
    v = center.velocity_m_s[0]
    energy = .5 * center.species.mass_kg * (v @ v) + changes
    velocity = np.tile(v, (len(p), 1))
    changed = changes != 0
    if np.any(changed):
        velocity[changed] = velocity_m_s(center.species, energy[changed], v)
    return ParticleRelease(center.species, p, np.ones(len(p)), np.full(len(p), center.time_s[0]),
                           center.position_m + offsets, velocity, role="reference", cohort=cohort)
