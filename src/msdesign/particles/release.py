"""保存固定母群及实验时钟上的粒子出生状态。"""

from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
import json
from typing import Literal

import numpy as np

from ..physics.quantities import array64, immutable, integer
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

    def __post_init__(self):
        if self.cohort is not None and (type(self.cohort) is not str or not self.cohort.strip()):
            raise ValueError("母群名称须为非空字符串")
        if type(self.species) is not Species:
            raise TypeError("一次释放须传入公共物种值 Species")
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

    @cached_property
    def _order(self):
        # Already increasing IDs need no index. Never subtract int64 endpoints.
        p = self.particle_id
        return None if np.all(p[1:] > p[:-1]) else immutable(np.argsort(p))

    @cached_property
    def birth_digest(self) -> str:
        """Persistent binding for external row numbers. Ordinary calculations never need it."""
        species = self.species
        header = ("SI-births-v1", self.cohort, species.kind, species.mass_kg, species.charge_c,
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
        if (not isinstance(other, ParticleRelease) or self.cohort != other.cohort
                or self.species != other.species
                or any(not np.array_equal(getattr(self, k), getattr(other, k)) for k in columns)):
            raise ValueError("观测与请求的出生母群或行序不符")
