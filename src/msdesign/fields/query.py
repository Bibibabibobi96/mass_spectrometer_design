"""Point queries in the experiment frame. No particle, solver or file handles."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import NamedTuple, Protocol

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.placement import xyz
from ..geometry.shapes import Surface, inside_faces, normal_at
from ..physics.quantities import immutable, real64, vector
from ..physics.gas import Gas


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
class GasSample:
    """Only a known empty composition or explicit zero densities denote vacuum."""

    status: FieldStatus
    gases: tuple[Gas, ...] = ()
    zone: str | None = None

    def __post_init__(self):
        if self.zone is not None and (type(self.zone) is not str or not self.zone.strip()):
            raise ValueError("气区名称须非空")
        gases = tuple(self.gases)
        if (type(self.status) is not FieldStatus or gases and self.status is not FieldStatus.VALID
                or any(type(g) is not Gas for g in gases) or len({g.species for g in gases}) != len(gases)):
            raise ValueError("气体状态无效或组分重复")
        object.__setattr__(self, "gases", gases)

    @property
    def vacuum(self):
        return self.status is FieldStatus.VALID and not any(g.density_m3 for g in self.gases)


class Field(Protocol):
    """Known time discontinuities and a point query suffice for a continuous region."""

    @property
    def breaks_s(self) -> tuple[float, ...]: ...

    def sample(self, position_m, time_s) -> FieldSample: ...


class VectorSamples(NamedTuple):
    """Values and status in the input order, including all invalid locations."""
    quantity: str
    time_s: float
    values: np.ndarray
    status: np.ndarray


def sample_vectors(field: Field, positions_m, time_s, *, quantity):
    """Query an existing field at an arbitrary point, line, section or volume."""
    if quantity not in ("electric_v_m", "magnetic_t"):
        raise ValueError("须指定电场或磁场分量组")
    p, t = xyz(positions_m), real64(time_s)
    values = np.full(p.shape, np.nan)
    status = np.empty(p.shape[:-1], dtype=f"U{max(map(len, FieldStatus))}")
    for i in np.ndindex(status.shape):
        sample = field.sample(p[i], t)
        value = getattr(sample, quantity)
        if value is not None:
            values[i] = value
        status[i] = ("missing" if value is None and sample.status == FieldStatus.VALID
                     else sample.status.value)
    return VectorSamples(quantity, t, immutable(values), np.frombuffer(
        status.tobytes(), dtype=status.dtype).reshape(status.shape))


class GasProvider(Protocol):
    @property
    def breaks_s(self) -> tuple[float, ...]: ...

    def sample(self, position_m, time_s) -> GasSample: ...


@dataclass(frozen=True)
class Region:
    """Intersection of inward half-spaces. A trial query stays on this branch."""

    faces: tuple[Surface, ...]
    sample: Callable[..., FieldSample | GasSample]
    solids: tuple[Body, ...] = ()
    cuts: tuple[Surface, ...] | Callable[..., tuple[Surface, ...]] = ()
    open_faces: tuple[Surface, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "faces", tuple(self.faces))
        object.__setattr__(self, "solids", tuple(self.solids))
        if not callable(self.cuts):
            object.__setattr__(self, "cuts", tuple(self.cuts))
        object.__setattr__(self, "open_faces", tuple(self.open_faces))
        if (not set(self.open_faces).issubset(self.faces) or not callable(self.sample)
                or any(type(body) is not Body for body in self.solids)
                or any(not isinstance(f, Surface) for f in self.faces)
                or not callable(self.cuts) and any(not isinstance(f, Surface) for f in self.cuts)):
            raise ValueError("场区需要外法向面和本区取场方法")

    @cached_property
    def exclusions(self):
        return tuple(s.faces for s in self.solids)

    def covers(self, point, towards=None):
        if not inside_faces(self.faces, point, towards):
            return False
        return not any(f.signed_distance_m(point) == 0 and
                       (towards is None or np.dot(towards, normal_at(f, point)) == 0) for f in self.open_faces)


def regions_of(field: Field | GasProvider):
    """The first covering region owns the point even if its measurement is missing."""
    regions = getattr(field, "regions", None)
    if regions is None:
        return (Region((), field.sample),)
    regions = tuple(regions)
    if not regions or any(type(r) is not Region for r in regions) or any(not r.faces for r in regions[:-1]):
        raise ValueError("按优先级给出场区，只有最后一区可以无界")
    return regions


def sample_regions(regions, position_m, time_s, result=FieldSample):
    p, t = vector(position_m, 3), real64(time_s)
    for region in regions:
        if region.covers(p):
            if any(s.contains(p) for s in region.solids):
                return result(FieldStatus.SOLID)
            return region.sample(p, t)
    return result(FieldStatus.OUTSIDE)


def local_branch(regions, point, towards):
    """Only entering a higher-priority region or leaving this one can change the branch."""
    interfaces = []
    for region in regions:
        interfaces.extend(region.faces)
        if region.covers(point, towards):
            for faces in region.exclusions:
                if inside_faces(faces, point, towards):
                    return FieldStatus.SOLID
                interfaces.extend(faces)
            cuts = region.cuts(point) if callable(region.cuts) else region.cuts
            return region.sample, interfaces, cuts
    return FieldStatus.OUTSIDE
