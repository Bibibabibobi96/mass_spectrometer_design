"""Point queries in the experiment frame. No particle, solver or file handles."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import Protocol

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.shapes import Surface, inside_faces
from ..physics.quantities import immutable, real64, vector
from .drive import breaks_s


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


class Field(Protocol):
    """Known time discontinuities and a point query suffice for a continuous region."""

    @property
    def breaks_s(self) -> tuple[float, ...]: ...

    def sample(self, position_m, time_s) -> FieldSample: ...


@dataclass(frozen=True)
class Region:
    """Intersection of inward half-spaces. A trial query stays on this branch."""

    faces: tuple[Surface, ...]
    sample: Callable[..., FieldSample]
    solids: tuple[Body, ...] = ()
    cuts: tuple[Surface, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "faces", tuple(self.faces))
        object.__setattr__(self, "solids", tuple(self.solids))
        object.__setattr__(self, "cuts", tuple(self.cuts))
        if (not callable(self.sample) or any(type(body) is not Body for body in self.solids)
                or any(not isinstance(f, Surface) for f in self.faces+self.cuts)):
            raise ValueError("场区需要外法向面和本区取场方法")

    @cached_property
    def exclusions(self):
        return tuple(s.faces for s in self.solids)

    def covers(self, point, towards=None):
        return inside_faces(self.faces, point, towards)


def regions_of(field: Field):
    """The first covering region owns the point even if its measurement is missing."""
    regions = getattr(field, "regions", None)
    if regions is None:
        return (Region((), field.sample),)
    regions = tuple(regions)
    if not regions or any(type(r) is not Region for r in regions) or any(not r.faces for r in regions[:-1]):
        raise ValueError("按优先级给出场区，只有最后一区可以无界")
    return regions


def sample_regions(regions, position_m, time_s):
    p, t = vector(position_m, 3), real64(time_s)
    for region in regions:
        if region.covers(p):
            return region.sample(p, t)
    return FieldSample(FieldStatus.OUTSIDE)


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
            return region.sample, interfaces, region.cuts
    return FieldStatus.OUTSIDE


@dataclass(frozen=True)
class RegionalField:
    """Explicit priority, highest first. All queries use experiment coordinates."""

    fields: tuple[Field, ...]

    def __post_init__(self):
        object.__setattr__(self, "fields", tuple(self.fields))
        regions_of(self)

    @cached_property
    def regions(self):
        return tuple(r for field in self.fields for r in regions_of(field))

    @property
    def breaks_s(self):
        return breaks_s(self.fields)

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)
