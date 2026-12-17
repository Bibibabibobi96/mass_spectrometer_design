"""Point samples and exact piecewise axial fields in SI units."""

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property

import numpy as np

from ..physics.quantities import array64, immutable, real64, vector
from .drive import PulseDrive, StaticDrive, breaks_s


class FieldStatus(StrEnum):
    VALID = "valid"
    OUTSIDE = "outside"
    SOLID = "solid"
    MISSING = "missing"


@dataclass(frozen=True, eq=False)
class FieldSample:
    """A missing component is unknown. A known zero must have three explicit zeros."""

    status: FieldStatus
    electric_v_m: np.ndarray | None = None
    magnetic_t: np.ndarray | None = None

    def __post_init__(self):
        known = self.electric_v_m is not None or self.magnetic_t is not None
        if type(self.status) is not FieldStatus or known != (self.status is FieldStatus.VALID):
            raise ValueError("有效场须有实测或计算分量，非有效状态不能携带场值")
        for name in ("electric_v_m", "magnetic_t"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, immutable(np.asarray(vector(value, 3))))


@dataclass(frozen=True)
class UniformField:
    """Unbounded reference in the experiment frame."""

    value: FieldSample
    breaks_s = ()

    def __post_init__(self):
        if type(self.value) is not FieldSample or self.value.status is not FieldStatus.VALID:
            raise ValueError("匀强场须显式给出已知分量")

    def sample(self, position_m, time_s):
        vector(position_m, 3)
        real64(time_s)
        return self.value


def _edges(values):
    edges = array64(values)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("轴向场需要至少两个严格递增的有限边界")
    return immutable(edges)


def _sample(field, position_m, time_s):
    _, _, z = vector(position_m, 3)
    t = real64(time_s)
    edges = field.edges_m
    if not edges[0] <= z <= edges[-1]:
        return FieldSample(FieldStatus.OUTSIDE)
    zone = min(np.searchsorted(edges, z, side="right")-1, len(edges)-2)
    return FieldSample(FieldStatus.VALID, (0., 0., field.ez_at(zone, t)))


@dataclass(frozen=True, eq=False)
class AxialField:
    edges_m: np.ndarray
    ez_v_m: np.ndarray
    breaks_s = ()
    sample = _sample

    def __post_init__(self):
        edges = _edges(self.edges_m)
        ez = array64(self.ez_v_m)
        if ez.shape != (len(edges)-1,):
            raise ValueError("轴向场需要每段一个有限场值")
        object.__setattr__(self, "edges_m", edges)
        object.__setattr__(self, "ez_v_m", immutable(ez))

    @classmethod
    def from_potentials(cls, edges_m, potentials_v):
        edges = _edges(edges_m)
        volts = vector(potentials_v, len(edges))
        return cls(edges, -np.diff(volts) / np.diff(edges))

    def ez_at(self, zone, time_s):
        real64(time_s)
        return self.ez_v_m[zone]

    def __eq__(self, other):
        return (type(other) is AxialField and np.array_equal(self.edges_m, other.edges_m)
                and np.array_equal(self.ez_v_m, other.ez_v_m))


@dataclass(frozen=True, eq=False)
class AxialVoltages:
    """Exact constant-field intervals, one voltage per ordered physical boundary."""

    edges_m: np.ndarray
    drives: tuple[StaticDrive | PulseDrive, ...]
    sample = _sample

    def __post_init__(self):
        edges = _edges(self.edges_m)
        drives = tuple(self.drives)
        if len(drives) != len(edges) or any(type(d) not in (StaticDrive, PulseDrive) for d in drives):
            raise ValueError("每个轴向边界都须指定一个静态或矩形脉冲驱动")
        object.__setattr__(self, "edges_m", edges)
        object.__setattr__(self, "drives", drives)

    @cached_property
    def breaks_s(self):
        return breaks_s(self.drives)

    def ez_at(self, zone, time_s):
        left = self.drives[zone].voltage_v(time_s)
        right = self.drives[zone+1].voltage_v(time_s)
        return (left-right) / (self.edges_m[zone+1]-self.edges_m[zone])

    def __eq__(self, other):
        return (type(other) is AxialVoltages and np.array_equal(self.edges_m, other.edges_m)
                and self.drives == other.drives)

