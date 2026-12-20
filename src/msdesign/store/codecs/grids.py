"""Static local vector maps. Keep each SI component independently accessible."""

import numpy as np

from ...fields.response import GridDomain
from ...geometry.placement import Placement


_UNITS = {"fixed_v_m": "V/m", "magnetic_t": "T"}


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
    import h5py

    with h5py.File(path, "r") as f:
        m = f.attrs
        if (quantity not in _UNITS or m["quantity"] != quantity or m["unit"] != _UNITS[quantity]
                or m["version"] != 1 or m["axes"] != "xyz" or m["frame"] != frame or m["basis"] != basis):
            raise ValueError("Field map revision, frame, source, quantity or unit mismatch")
        axes = [f[f"axes_m/{axis}"] for axis in "xyz"]
        shape = tuple(map(len, axes))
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
        for i, axis in enumerate("xyz"):
            data = f[f"{quantity}/{axis}"]
            if data.shape != shape or data.dtype != "float64" or axes[i].dtype != "float64":
                raise ValueError("Map axes or components differ from float64 grid")
            data.read_direct(values, source_sel=region, dest_sel=np.s_[..., i])
        return GridDomain(m["name"], local, placement=Placement(m["rotation"], m["translation_m"]),
                          problem=m.get("problem"),
                          **{quantity: values})
