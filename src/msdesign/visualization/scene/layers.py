"""Optional PyVista adapters. Operate on a supplied plotter, never its window or event loop."""

import numpy as np

from ...geometry.placement import xyz
from ...physics.quantities import integer
from .. import style as s


def plotter(*, off_screen=False, **kwargs):
    import pyvista as pv

    view = pv.Plotter(off_screen=off_screen, **kwargs)
    view.set_background(s.PAPER)
    view.enable_parallel_projection()
    return view


def add(view, mesh, *, label, scale=None, **style):
    """Return one independent actor. The caller manages bars, legend, camera and rendering."""
    options = dict(color=s.METAL, lighting=True)
    if scale is not None:
        if scale.label not in mesh.array_names:
            raise ValueError("The color scale must identify the displayed quantity")
        options = dict(scalars=scale.label, cmap=scale.cmap, clim=scale.limits,
                       nan_color=s.GRID, lighting=False)
    return view.add_mesh(mesh.copy(deep=False), label=label, show_scalar_bar=False,
                         reset_camera=False, render=False, **(options | style))


def surface(key, vertices_m, triangles):
    """Use one placed body per mesh. Never infer CAD face IDs from a tessellation."""
    import pyvista as pv

    points, cells = xyz(vertices_m), np.asarray(triangles)
    if (points.ndim != 2 or cells.ndim != 2 or cells.shape[1] != 3 or not len(cells)
            or cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= len(points)):
        raise ValueError("Expected finite vertices and zero-based triangle indices")
    mesh = pv.PolyData.from_regular_faces(points.copy(), cells.astype(np.int64, copy=True))
    instance, body = key
    mesh.field_data["instance"] = [instance]
    mesh.field_data["body"] = [body]
    return mesh


def region(box):
    """Independent wireframe for one requested, computed, reliable or active SI box."""
    import pyvista as pv

    mesh = pv.PolyData(box.corners_m)
    mesh.lines = np.asarray([(2, i, i+bit) for bit in (1, 2, 4)
                             for i in range(8) if not i & bit]).ravel()
    return mesh


def trajectory_mesh(rows):
    """One vertex per original sample and one polyline per uninterrupted path."""
    import pyvista as pv

    mesh = pv.PolyData(rows.position_m, deep=True)
    if rows.paths:
        mesh.lines = np.concatenate([np.r_[b-a, a:b] for a, b in rows.paths])
    mesh.field_data["trial"] = [rows.trial]
    mesh.field_data["population"] = [rows.population]
    if rows.event:
        mesh.field_data["event"] = list(rows.event)
    mesh.point_data["time_s"] = rows.time_s.copy()
    mesh.point_data["particle_id"] = rows.particle_id.copy()
    mesh.point_data["row"] = np.arange(mesh.n_points)
    if rows.sample is not None:
        mesh.point_data["sample"] = rows.sample.copy()
    mesh.set_active_scalars(None)
    return mesh


def pick_sample(mesh, point_id, rows):
    """Only original points are samples. Interpolated or stale display points cannot identify one."""
    i = integer(point_id)
    if not 0 <= i < mesh.n_points:
        raise IndexError(i)
    row = integer(mesh.point_data["row"][i])
    pick = rows.pick(row)
    if (mesh.field_data["trial"][0] != pick.trial or mesh.field_data["population"][0] != pick.population
            or tuple(mesh.field_data.get("event", ())) != (pick.event or ())
            or mesh.point_data["particle_id"][i] != pick.particle_id or mesh.point_data["time_s"][i] != pick.time_s
            or ("sample" in mesh.point_data) != (pick.sample is not None)
            or (pick.sample is not None and mesh.point_data["sample"][i] != pick.sample)
            or not np.array_equal(mesh.points[i], rows.position_m[row])):
        raise ValueError("Picked vertex does not match an original sample")
    return pick
