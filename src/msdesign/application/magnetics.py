"""Bind static field inputs to the public query and tracking providers."""

from dataclasses import replace
import json
from math import prod
from pathlib import Path

import numpy as np

from ..fields.electric import UniformField
from ..fields.magnetic import circular_coil, magnetized_sphere, straight_wire, superpose
from ..fields.query import measure
from ..fields.response import GridDomain
from ..fields.samples import FieldSample, FieldStatus
from ..geometry.extent import Extent
from ..geometry.placement import Placement
from ..physics.quantities import array64, integer
from ..store.codecs.grids import read_grid, write_grid


def field_map(path, frame, basis, *, quantity="electric_v_m", rotation=Placement().rotation,
              translation_m=(0., 0., 0.)):
    """Apply an additional installation pose to a saved static HDF5 map."""
    if quantity not in ("electric_v_m", "magnetic_t"):
        raise ValueError("Select an electric or magnetic vector map")
    pose = Placement(rotation, translation_m)
    grid = read_grid(path, frame=frame, basis=basis,
                     quantity="fixed_v_m" if quantity == "electric_v_m" else quantity)
    return grid if pose == Placement() else replace(grid, placement=pose.compose(grid.placement))


def _source(box, /, kind, *, rotation=Placement().rotation, translation_m=(0., 0., 0.), **inputs):
    if kind == "map":
        if box is not None:
            raise ValueError("Use an existing map directly. Export only prescribed sources.")
        return field_map(**inputs, quantity="magnetic_t", rotation=rotation, translation_m=translation_m)
    pose = Placement(rotation, translation_m)
    if kind == "uniform" and inputs.keys() == {"magnetic_t"}:
        return UniformField(FieldSample(FieldStatus.VALID, magnetic_t=pose.vector(inputs["magnetic_t"])))
    build = {"coil": circular_coil, "wire": straight_wire, "sphere": magnetized_sphere}
    if kind not in build:
        raise ValueError("Specify a uniform magnetic vector, coil, wire, magnetized sphere or map")
    source = build[kind](**inputs, placement=pose)
    if box is None:
        return source
    # Physical sources can be entirely between valid nodes. A sphere's support
    # is independent of its magnetic axis. Enclose filaments in source axes.
    if kind == "sphere":
        center = pose.translation_m
        overlaps = np.linalg.norm(center - np.clip(center, box.low_m, box.high_m)) <= inputs["radius_m"]
    else:
        corners = box.corners_m
        local, error = pose.local_position(corners), pose.local_roundoff_m(corners)
        lo, hi = (local-error).min(axis=0), (local+error).max(axis=0)
        nearest = np.abs(np.clip(0., lo, hi))
        if kind == "coil":
            r = inputs["radius_m"]
            overlaps = (nearest[2] == 0 and np.linalg.norm(nearest[:2]) <= r
                        <= np.linalg.norm(np.maximum(-lo, hi)[:2]))
        else:
            overlaps = not nearest[:2].any() and nearest[2] <= inputs["length_m"]/2
    if overlaps:
        raise ValueError(f"Choose a map box clear of the {kind} in its local frame")
    return source


def magnetic_field(sources, *, map_box=None):
    """An empty source list leaves the magnetic force disabled."""
    if type(sources) not in (tuple, list):
        raise ValueError("Specify a sequence of magnetic sources")
    try:
        return superpose(*(_source(map_box, **item) for item in sources)) if sources else None
    except TypeError as error:
        raise ValueError(f"Invalid magnetic source inputs: {error}") from error


def _axes(box, shape, max_nodes):
    shape = tuple(map(integer, shape))
    if len(shape) != 3 or min(shape) < 2 or prod(shape) > integer(max_nodes):
        raise ValueError(f"Use at least two nodes per axis and at most {max_nodes:,} total")
    return tuple(np.linspace(a, b, n) for a, b, n in zip(box.low_m, box.high_m, shape, strict=True))


def _save(path, sources, basis, axes, points_m, values_t):
    problem = json.dumps(sources, sort_keys=True, allow_nan=False, default=lambda x: x.tolist())
    grid = GridDomain.from_samples("Static magnetic field", axes, points_m,
                                   magnetic_t=array64(values_t), problem=problem)
    write_grid(path, grid, frame="lab", basis=basis)
    return dict(kind="map", path=str(Path(path).resolve()), frame="lab", basis=basis)


def _vacuum_box(bounds_m, sources):
    box = Extent(*bounds_m)
    lo, hi = np.asarray(box.low_m), np.asarray(box.high_m)
    near = np.linalg.norm(np.clip(0., lo[:2], hi[:2]))
    far = np.linalg.norm(np.maximum(-lo[:2], hi[:2]))
    for part in sources:
        a, b = part["r_m"]
        c, d = part["z_m"]
        if max(a, near) <= min(b, far) and max(c, lo[2]) <= min(d, hi[2]):
            raise ValueError("Keep the entire magnetic sampling box clear of windings and materials")
    return box


def magnetic_points(bounds_m, shape, *, sources, max_nodes=100_000):
    """Vacuum sampling volume, laboratory xyz coordinates with z changing fastest."""
    axes = _axes(_vacuum_box(bounds_m, sources), shape, max_nodes)
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def save_solved_map(path, points_m, values_t, *, sources, basis):
    """Store a complete ordered vacuum query with its native solution identity."""
    points = array64(points_m)
    if points.ndim != 2 or not len(points) or points.shape[1] != 3:
        raise ValueError("Specify a complete xyz sampling volume")
    _vacuum_box((points.min(axis=0), points.max(axis=0)), sources)
    return _save(path, sources, basis, tuple(map(np.unique, points.T)), points, values_t)


def save_magnetic_map(path, sources, bounds_m, shape, *, max_nodes=100_000):
    """Sample once in lab xyz. Return a replacement for the entire source list."""
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    box = Extent(*bounds_m)
    axes = _axes(box, shape, max_nodes)
    field = magnetic_field(sources, map_box=box)
    if field is None:
        raise ValueError("Add a magnetic source before sampling")
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    basis = "prescribed static sources/1"
    samples = measure(field, points, 0., quantity="magnetic_t", condition=basis)
    if not samples.valid.all():
        raise ValueError("Every node needs a valid magnetic field")
    return _save(path, sources, basis, axes, points, samples.values)
