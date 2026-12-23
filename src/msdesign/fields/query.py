"""Point queries in the experiment frame. No particle, solver or file handles."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from typing import Protocol

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.placement import xyz
from ..geometry.shapes import Surface, inside_faces
from ..physics.quantities import array64, immutable, integer, real64, vector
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
    potential_v: float | None = None

    def __post_init__(self):
        if self.potential_v is not None:
            object.__setattr__(self, "potential_v", real64(self.potential_v))
        known = self.electric_v_m is not None or self.magnetic_t is not None or self.potential_v is not None
        if type(self.status) is not FieldStatus or known != (self.status is FieldStatus.VALID):
            raise ValueError("Only valid fields can carry measured or computed components")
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
            raise ValueError("Empty gas zone name")
        gases = tuple(self.gases)
        if (type(self.status) is not FieldStatus or gases and self.status is not FieldStatus.VALID
                or any(type(g) is not Gas for g in gases) or len({g.species for g in gases}) != len(gases)):
            raise ValueError("Invalid gas state or duplicate species")
        object.__setattr__(self, "gases", gases)

    @property
    def vacuum(self):
        return self.status is FieldStatus.VALID and not any(g.density_m3 for g in self.gases)


class Field(Protocol):
    """Known time discontinuities and a point query suffice for a continuous region."""

    @property
    def breaks_s(self) -> tuple[float, ...]: ...

    def sample(self, position_m, time_s) -> FieldSample: ...


@dataclass(frozen=True, eq=False)
class Readings:
    """One SI quantity in experiment axes. A scalar clock denotes a snapshot."""
    quantity: str
    condition: str
    positions_m: np.ndarray
    time_s: float | np.ndarray
    values: np.ndarray
    status: np.ndarray | str = "valid"
    source: str = "query"
    side: str | None = None
    sample_key: tuple[str, str, int] | None = None

    def __post_init__(self):
        if self.sample_key is not None:
            trial, group, series = self.sample_key
            if not all(isinstance(s, str) and s.strip() for s in (trial, group)):
                raise ValueError("Identify the originating sample series")
            object.__setattr__(self, "sample_key", (trial, group, integer(series)))
        if self.quantity not in ("potential_v", "electric_v_m", "magnetic_t"):
            raise ValueError("Choose potential, electric field or magnetic field")
        if (self.source not in ("query", "raw", "recovered", "projected", "force_expression",
                                "integration", "measured")
                or type(self.condition) is not str or not self.condition.strip()
                or self.side is not None and (type(self.side) is not str or not self.side.strip())):
            raise ValueError("Identify the condition and extraction stage")
        p, t = xyz(self.positions_m), array64(self.time_s)
        shape = p.shape[:-1]
        status = np.asarray(self.status, dtype=str)
        if (not p.size or t.shape not in ((), shape) or status.shape not in ((), shape)
                or not np.isin(status, tuple(s.value for s in FieldStatus)).all()):
            raise ValueError("Align locations, field status and clock")
        status = np.broadcast_to(status, shape)
        scalar = self.quantity == "potential_v"
        v = array64(self.values, allow_missing=True) if scalar else xyz(self.values, allow_absent=True)
        if v.shape != (shape if scalar else p.shape) or not np.array_equal(
                np.isfinite(v if scalar else v[..., 0]), status == "valid"):
            raise ValueError("Each valid location needs one finite value, all others require NaN")
        object.__setattr__(self, "positions_m", immutable(p))
        object.__setattr__(self, "values", immutable(v))
        object.__setattr__(self, "time_s", immutable(t) if t.ndim else float(t))
        object.__setattr__(self, "status", np.frombuffer(status.tobytes(), dtype=status.dtype).reshape(shape))

    @property
    def valid(self):
        return self.status == "valid"

    def snapshot_time_s(self):
        """One experiment instant, whether recorded once or repeated at every site."""
        times = np.ravel(self.time_s)
        if np.any(times != times[0]):
            raise ValueError("A frozen field requires a common time")
        return float(times[0])


def measure(field: Field, positions_m, time_s, *, quantity, condition):
    """Query one requested quantity on one block. Never infer potential from a vector map."""
    if quantity not in ("potential_v", "electric_v_m", "magnetic_t"):
        raise ValueError("Unknown field quantity")
    p, clock = xyz(positions_m), array64(time_s)
    if clock.shape not in ((), p.shape[:-1]):
        raise ValueError("Specify a snapshot or one time per position")
    times = np.broadcast_to(clock, p.shape[:-1])
    scalar = quantity == "potential_v"
    values = np.full(times.shape if scalar else p.shape, np.nan)
    status = np.empty(times.shape, dtype=f"U{max(map(len, FieldStatus))}")
    # Restrictions clip the domain but leave the selected field's reference unchanged.
    base = field
    while isinstance(base, RestrictedField):
        base = base.field
    potential = getattr(base, "potential_v", None)
    for i in np.ndindex(times.shape):
        sample = field.sample(p[i], times[i])
        status[i] = sample.status.value
        if sample.status == FieldStatus.VALID:
            value = getattr(sample, quantity)
            if scalar and value is None and potential is not None:
                value = potential(p[i], times[i])
            if value is None:
                status[i] = "missing"
            else:
                values[i] = value
    return Readings(quantity, condition, p, clock, values, status)


def measure_blocks(field, positions_m, time_s, *, quantity, condition, block_size):
    """Read the leading axis by slice, including when backed by a mapped dataset."""
    n = integer(block_size)
    if n < 1 or not len(positions_m) or np.ndim(time_s) and len(time_s) != len(positions_m):
        raise ValueError("Require aligned nonempty blocks and a positive block size")
    for start in range(0, len(positions_m), n):
        block = slice(start, start+n)
        yield measure(field, positions_m[block], time_s[block] if np.ndim(time_s) else time_s,
                      quantity=quantity, condition=condition)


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
            raise ValueError("Specify outward faces and field sampler")

    @cached_property
    def exclusions(self):
        return tuple(s.faces for s in self.solids)

    def covers(self, point, towards=None):
        return inside_faces(self.faces, point, towards, open_faces=self.open_faces)


def regions_of(field: Field | GasProvider):
    """The first covering region owns the point even if its measurement is missing."""
    regions = getattr(field, "regions", None)
    if regions is None:
        return (Region((), field.sample),)
    regions = tuple(regions)
    if not regions or any(type(r) is not Region for r in regions) or any(not r.faces for r in regions[:-1]):
        raise ValueError("Order regions by priority, only last may be unbounded")
    return regions


def sample_regions(regions, position_m, time_s, result=FieldSample):
    p, t = vector(position_m, 3), real64(time_s)
    for region in regions:
        if region.covers(p):
            if any(s.contains(p) for s in region.solids):
                return result(FieldStatus.SOLID)
            return region.sample(p, t)
    return result(FieldStatus.OUTSIDE)


@dataclass(frozen=True)
class RestrictedField:
    """Intersect a known field with additional faces. No extrapolation or implicit exterior."""
    field: Field
    faces: tuple[Surface, ...]

    def __post_init__(self):
        object.__setattr__(self, "faces", tuple(self.faces))
        if not self.faces:
            raise ValueError("Specify a finite restriction")

    @property
    def breaks_s(self):
        return self.field.breaks_s

    @cached_property
    def regions(self):
        return tuple(replace(r, faces=r.faces+self.faces) for r in regions_of(self.field))

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)


def local_branch(regions, point, towards):
    """Only entering a higher-priority region or leaving this one can change the branch."""
    interfaces = []
    for region in regions:
        interfaces.extend(region.faces)
        if region.covers(point, towards):
            for faces in region.exclusions:
                if inside_faces(faces, point, towards, open_faces=faces):
                    return FieldStatus.SOLID
                interfaces.extend(faces)
            cuts = region.cuts(point) if callable(region.cuts) else region.cuts
            return region.sample, interfaces, cuts
    return FieldStatus.OUTSIDE
