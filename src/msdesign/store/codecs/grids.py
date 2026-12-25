"""Static local vector maps. Keep each SI component independently accessible."""

import numpy as np

from ...fields.response import GridDomain
from ...geometry.placement import Placement


_UNITS = {"fixed_v_m": "V/m", "magnetic_t": "T"}


def grid_bytes(shape, *, layout="blocks"):
    """Raw SI payload and estimated file size. Edge chunks can include padding."""
    from math import prod
    shape = tuple(map(int, shape))
    if layout not in ("blocks", "contiguous") or len(shape) != 3 or min(shape) < 2:
        raise ValueError("Specify a three-dimensional map layout")
    raw = 8*(sum(shape)+3*prod(shape))
    chunks = prod((n+31)//32 for n in shape) if layout == "blocks" else 1
    padded = prod(min(32, n) for n in shape)*chunks if layout == "blocks" else prod(shape)
    return raw, 8*sum(shape)+24*padded+512*chunks+(32 << 10)


def write_grid(path, grid, *, frame, basis, layout="blocks"):
    """Save one static map without discarding obstacles or drive responses."""
    import h5py

    if grid.per_volt or grid.solids:
        raise ValueError("Static map cannot drop voltage response or solid boundaries")
    if layout not in ("blocks", "contiguous") or not all(
            isinstance(s, str) and s.strip() for s in (frame, basis)):
        raise ValueError("Specify field layout, frame and source")
    key = "magnetic_t" if grid.magnetic_t is not None else "fixed_v_m"
    values = getattr(grid, key)
    shape = values.shape[:3]
    options = {}
    if layout == "blocks":
        options = dict(chunks=tuple(min(32, n) for n in shape), shuffle=True,
                       compression="gzip", compression_opts=1)
    with h5py.File(path, "x") as f:
        f.attrs.update(version=1, name=grid.name, frame=frame, basis=basis, axes="xyz", quantity=key,
                       unit=_UNITS[key], rotation=grid.placement.rotation,
                       translation_m=grid.placement.translation_m)
        if grid.problem is not None:
            f.attrs["problem"] = grid.problem
        for i, axis in enumerate("xyz"):
            f.create_dataset(f"axes_m/{axis}", data=grid.axes_m[i])
            data = f.create_dataset(f"{key}/{axis}", shape, dtype="f8", **options)
            for start in range(0, shape[0], 32):
                data[start:start+32] = values[start:start+32, ..., i]


def read_grid(path, *, frame, basis, quantity, region=None):
    """Read an exact local xyz box. Keep the original pose, coordinates and missing nodes."""
    grid, = iter_grid_regions(path, frame=frame, basis=basis, quantity=quantity, regions=(region,))
    return grid


def iter_grid_regions(path, *, frame, basis, quantity, regions):
    """Read requested boxes in order, sharing the file and its component chunk caches."""
    import h5py

    with h5py.File(path, "r") as f:
        m = f.attrs
        if (quantity not in _UNITS or m["quantity"] != quantity or m["unit"] != _UNITS[quantity]
                or m["version"] != 1 or m["axes"] != "xyz" or m["frame"] != frame or m["basis"] != basis):
            raise ValueError("Field map revision, frame, source, quantity or unit mismatch")

        def datasets(group):
            if not isinstance(f.get(group, getlink=True), h5py.HardLink):
                raise ValueError("Expected a local grid group")
            node = f[group]
            if not isinstance(node, h5py.Group) or not all(
                    isinstance(node.get(k, getlink=True), h5py.HardLink) for k in "xyz"):
                raise ValueError("Missing or redirected grid component")
            parts = [node[k] for k in "xyz"]
            if any(not isinstance(d, h5py.Dataset) or d.is_virtual or d.external for d in parts):
                raise ValueError("Grid requires self-contained datasets")
            return parts

        axes = datasets("axes_m")
        shape = tuple(map(len, axes))
        components = datasets(quantity)
        if any(a.ndim != 1 or a.dtype != "float64" for a in axes) or any(
                d.shape != shape or d.dtype != "float64" for d in components):
            raise ValueError("Map axes or components differ from float64 grid")
        pose = Placement(m["rotation"], m["translation_m"])
        for region in regions:
            region = (slice(None),)*3 if region is None else tuple(region)
            if len(region) != 3 or any(
                    not isinstance(s, slice) or s.step not in (1, None) or
                    s.start is not None and not 0 <= s.start < n or
                    s.stop is not None and not 0 < s.stop <= n
                    for s, n in zip(region, shape)):
                raise ValueError("Specify contiguous in-domain xyz range")
            local = tuple(a[s] for a, s in zip(axes, region, strict=True))
            if min(map(len, local)) < 2:
                raise ValueError("Field map needs two nodes per axis")
            values = np.empty((*map(len, local), 3))
            for i, data in enumerate(components):
                data.read_direct(values, source_sel=region, dest_sel=np.s_[..., i])
            yield GridDomain(m["name"], local, placement=pose, problem=m.get("problem"), **{quantity: values})
