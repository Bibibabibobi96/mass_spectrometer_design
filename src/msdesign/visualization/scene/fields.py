"""SI display grids with explicit association, node order and validity."""

import numpy as np

from ...geometry.placement import xyz
from ...physics.quantities import array64, real64


def grid(axes_m, values, *, quantity, association, placement=None):
    """xyz arrays use the first index fastest in VTK. No resampling or implicit cell averaging."""
    import pyvista as pv

    axes = tuple(array64(a) for a in axes_m)
    if len(axes) != 3 or any(a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0) for a in axes):
        raise ValueError("Three increasing grid axes required")
    if association not in ("point", "cell"):
        raise ValueError("Specify point or cell data")
    shape = tuple(len(a)-(association == "cell") for a in axes)
    a = array64(values, allow_missing=True)
    if a.shape != shape:
        raise ValueError("Grid data must match xyz coordinates and association")
    mesh = pv.RectilinearGrid(*[x.copy() for x in axes])
    if placement is not None:
        mesh = mesh.cast_to_structured_grid()
        mesh.points = placement.position(mesh.points)
    target = mesh.point_data if association == "point" else mesh.cell_data
    target[quantity] = a.flatten(order="F")
    return mesh


def plane(positions_m, values, *, quantity):
    """Use actual section positions including arbitrary orientation. C order runs along u."""
    import pyvista as pv

    p, a = xyz(positions_m), array64(values, allow_missing=True)
    if p.ndim != 3 or a.shape != p.shape[:2] or min(a.shape) < 2:
        raise ValueError("Expected one scalar per (v, u) section point")
    mesh = pv.StructuredGrid()
    mesh.points = p.reshape(-1, 3).copy()
    mesh.dimensions = a.shape[1], a.shape[0], 1
    mesh.point_data[quantity] = a.flatten()
    return mesh


def arrows(positions_m, vectors, *, reference, length_m):
    """The same physical reference vector has the same displayed length on every layer."""
    import pyvista as pv

    p, a = xyz(positions_m), xyz(vectors, allow_absent=True)
    factor, ref = real64(length_m), real64(reference)
    if a.shape != p.shape or min(factor, ref) <= 0:
        raise ValueError("Require one vector per location and a positive reference scale")
    valid = np.isfinite(a[..., 0]) & np.any(a != 0, axis=-1)
    if not valid.any():
        return pv.PolyData()
    mesh = pv.PolyData(p[valid])
    mesh["direction"] = a[valid]
    return mesh.glyph(orient="direction", scale="direction", factor=factor/ref)


def isosurface(mesh, *, quantity, levels):
    """Only continuous point values. Drop every cell touching an unknown vertex."""
    import pyvista as pv

    data = mesh.point_data[quantity]
    levels = array64(levels)
    if data.ndim != 1 or levels.ndim != 1 or not levels.size:
        raise ValueError("Specify scalar point data and explicit isovalues")
    if not np.all(np.isfinite(data)):
        mesh = mesh.extract_points(np.isfinite(data), adjacent_cells=False)
        if not mesh.n_cells:
            return pv.PolyData()
    return mesh.contour(isosurfaces=levels.tolist(), scalars=quantity)
