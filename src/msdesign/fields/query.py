"""Point queries in the experiment frame. No particle, solver or file handles."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Protocol

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.placement import xyz
from ..geometry.shapes import Surface, inside_faces
from ..physics.quantities import array64, integer, real64, vector
from .samples import FieldSample, FieldStatus, GasSample, Readings


_TILE_BYTES = 8 << 20


class Field(Protocol):
    """Known time discontinuities and a point query suffice for a continuous region."""

    @property
    def breaks_s(self) -> tuple[float, ...]: ...

    def sample(self, position_m, time_s) -> FieldSample: ...


def _points(field, regions, points, times, quantity, towards, values, status):
    """Resolve ownership before evaluating a region. Missing values never fall through."""
    base = field
    while isinstance(base, RestrictedField):
        base = base.field
    potential = getattr(base, "potential_v", None) if quantity == "potential_v" else None
    pending = np.arange(len(points))
    for region in regions:
        if not len(pending):
            break
        p = points[pending]
        if towards is not None:
            mask = np.array([region.covers(x, towards) for x in p])
        else:
            mask = np.broadcast_to(region.covers(p), (len(p),))
        rows, pending = pending[mask], pending[~mask]
        for solid in region.solids:
            if not len(rows):
                break
            if towards is None:
                inside = solid.contains(points[rows])
            else:
                faces = solid.faces
                inside = np.array([inside_faces(faces, x, towards, open_faces=faces) for x in points[rows]])
            status[rows[inside]] = "solid"
            rows = rows[~inside]
        if not len(rows):
            continue
        if region.batch is not None:
            result = region.batch(points[rows], times[rows], quantity)
            if result is not None:
                data, flags = result
                if np.shape(data) != (len(rows), *values.shape[1:]) or np.shape(flags) not in ((), rows.shape):
                    raise ValueError("Align batch results to selected points")
                values[rows], status[rows] = data, flags
                continue
        for i in rows:
            sample = region.sample(points[i], times[i])
            status[i] = sample.status.value
            if sample.status == FieldStatus.VALID:
                value = getattr(sample, quantity)
                if value is None and potential is not None:
                    value = potential(points[i], times[i])
                if value is None:
                    status[i] = "missing"
                else:
                    values[i] = value


def _tile_size(regions, budget):
    # Estimate temporary SI vectors, corner indices, masks and channel contributions.
    return integer(budget) // (1024 + 64*max(r.channels for r in regions))


def measure(field: Field, positions_m, time_s, *, quantity, condition, towards=None):
    """Snapshot or paired times. An optional direction selects the spatial limit, never a force law."""
    if quantity not in ("potential_v", "electric_v_m", "magnetic_t"):
        raise ValueError("Unknown field quantity")
    p, clock = xyz(positions_m), array64(time_s)
    shape = p.shape[:-1]
    if not p.size or clock.shape not in ((), shape):
        raise ValueError("Specify a snapshot or one time per position")
    if towards is not None:
        towards = vector(towards, 3)
        if not any(towards):
            raise ValueError("Specify a nonzero direction")
    regions = regions_of(field)
    points = p.reshape(-1, 3)
    times = np.broadcast_to(clock, shape).reshape(-1)
    values = np.full(len(points) if quantity == "potential_v" else points.shape, np.nan)
    status = np.full(len(points), "outside", dtype=f"U{max(map(len, FieldStatus))}")
    size = max(1, _tile_size(regions, _TILE_BYTES))
    for start in range(0, len(points), size):
        part = slice(start, start+size)
        _points(field, regions, points[part], times[part], quantity, towards, values[part], status[part])
    return Readings(quantity, condition, p, clock, values.reshape(shape + values.shape[1:]),
                    status.reshape(shape), side=None if towards is None else f"towards {towards}")


def measure_blocks(field, positions_m, time_s, *, quantity, condition, block_size=None,
                   max_work_bytes=None, towards=None):
    """Slice in row order without loading a mapped volume. Limits count points, not planes.

    max_work_bytes budgets one temporary tile, excluding retained input and previous results.
    """
    p = positions_m if hasattr(positions_m, "shape") else xyz(positions_m)
    t = time_s if hasattr(time_s, "shape") else array64(time_s)
    shape = p.shape[:-1]
    if not shape or min(shape) < 1 or p.shape[-1:] != (3,) or t.shape not in ((), shape):
        raise ValueError("Require aligned nonempty blocks")
    budget = _TILE_BYTES if max_work_bytes is None else max_work_bytes
    n = _tile_size(regions_of(field), budget)
    if block_size is not None:
        n = min(n, integer(block_size))
    if n < 1:
        raise ValueError("Specify a positive point limit or sufficient workspace")
    axis = len(shape)-1
    while axis and shape[axis] <= n:
        n //= shape[axis]
        axis -= 1
    for prefix in np.ndindex(shape[:axis]):
        for start in range(0, shape[axis], n):
            key = (*prefix, slice(start, start+n))
            yield measure(field, p[key], t[key] if t.shape else t, quantity=quantity,
                          condition=condition, towards=towards)


class GasProvider(Protocol):
    @property
    def breaks_s(self) -> tuple[float, ...]: ...

    def sample(self, position_m, time_s) -> GasSample: ...


@dataclass(frozen=True)
class Region:
    """A trial stays on one branch. Optional batch(points, times, quantity) returns
    aligned values and status, or None for a quantity only the point path supports.
    """

    faces: tuple[Surface, ...]
    sample: Callable[..., FieldSample | GasSample]
    solids: tuple[Body, ...] = ()
    cuts: tuple[Surface, ...] | Callable[..., tuple[Surface, ...]] = ()
    open_faces: tuple[Surface, ...] = ()
    batch: Callable | None = None
    channels: int = 0

    def __post_init__(self):
        object.__setattr__(self, "faces", tuple(self.faces))
        object.__setattr__(self, "solids", tuple(self.solids))
        if not callable(self.cuts):
            object.__setattr__(self, "cuts", tuple(self.cuts))
        object.__setattr__(self, "open_faces", tuple(self.open_faces))
        if (not set(self.open_faces).issubset(self.faces) or not callable(self.sample)
                or self.batch is not None and not callable(self.batch) or integer(self.channels) < 0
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
