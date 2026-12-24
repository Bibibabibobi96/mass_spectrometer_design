"""Optional PyVista adapters. Operate on a supplied plotter, never its window or event loop."""

import numpy as np

from ...geometry.placement import xyz
from ...physics.quantities import integer
from .. import style as s


def plotter(*, off_screen=False, axes=True, **kwargs):
    import pyvista as pv

    view = pv.Plotter(off_screen=off_screen, **kwargs)
    view.set_background(s.PAPER)
    view.theme.allow_empty_mesh = True  # A first frame may precede every birth.
    for renderer in view.renderers:
        renderer.enable_parallel_projection()
        if axes:
            renderer.add_axes()
    return view


def add(view, mesh, *, label, scale=None, **style):
    """Return one independent actor. The caller manages bars, legend, camera and rendering."""
    options = (dict(color=s.TRACK, lighting=False) if "particle_id" in mesh.point_data
               else dict(color=s.METAL, lighting=True))
    if scale is not None:
        if (scale.label in mesh.point_data) == (scale.label in mesh.cell_data):
            raise ValueError("The color scale must identify one point or cell quantity")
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
    mesh.user_dict.update(instance=instance, body=body)
    return mesh


def region(box):
    """Independent wireframe for one requested, computed, reliable or active SI box."""
    import pyvista as pv

    mesh = pv.PolyData()
    mesh.points = box.corners_m.copy()
    mesh.lines = np.asarray([(2, i, i+bit) for bit in (1, 2, 4)
                             for i in range(8) if not i & bit]).ravel()
    return mesh


def reference_mesh(xyz_m):
    """One design polyline. Its vertices cannot be picked as particle samples."""
    import pyvista as pv

    mesh = pv.PolyData()
    mesh.points = s.reference_points(xyz_m).copy()
    mesh.lines = np.r_[mesh.n_points, :mesh.n_points]
    return mesh


def probe_mesh(positions_m, *, readings=None):
    """Preview sites or one aligned result. VTK owns a copy, row indexes the original C order."""
    import pyvista as pv

    points = xyz(positions_m)
    mesh = pv.PolyData(points.reshape(-1, 3), deep=True)
    mesh.point_data["row"] = np.arange(mesh.n_points)
    if readings is not None:
        if not np.array_equal(readings.positions_m, points):
            raise ValueError("The measurement points or order changed")
        values = readings.values
        mesh.point_data[readings.quantity] = values.reshape((mesh.n_points, *values.shape[points.ndim-1:])).copy()
        mesh.point_data["time_s"] = np.broadcast_to(readings.time_s, readings.status.shape).flatten()
        mesh.point_data["status"] = readings.status.flatten()
        mesh.user_dict.update(condition=readings.condition, source=readings.source, side=readings.side,
                              sample_key=readings.sample_key)
    mesh.set_active_scalars(None)
    return mesh


def trajectory_mesh(rows):
    """One vertex per original sample and one polyline per uninterrupted path."""
    import pyvista as pv

    if rows.paths:
        mesh = pv.PolyData()
        mesh.points = rows.position_m.copy()
        mesh.lines = np.concatenate([np.r_[b-a, a:b] for a, b in rows.paths])
        indices = rows.isolated
        if indices.size:
            mesh.verts = np.column_stack((np.ones_like(indices), indices)).ravel()
    else:
        mesh = pv.PolyData(rows.position_m, deep=True)
    mesh.user_dict.update(trial=rows.trial, population=rows.population, event=rows.event, evaluation=rows.evaluation)
    if rows.interpolated is not None:
        mesh.point_data["interpolated"] = rows.interpolated.copy()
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
    identity = mesh.user_dict
    inferred = "interpolated" in mesh.point_data and mesh.point_data["interpolated"][i]
    if (("interpolated" if inferred else identity["evaluation"]) != pick.evaluation
            or identity["trial"] != pick.trial or identity["population"] != pick.population
            or tuple(identity["event"] or ()) != (pick.event or ())
            or mesh.point_data["particle_id"][i] != pick.particle_id or mesh.point_data["time_s"][i] != pick.time_s
            or ("sample" in mesh.point_data) != (pick.sample is not None)
            or (pick.sample is not None and mesh.point_data["sample"][i] != pick.sample)
            or not np.array_equal(mesh.points[i], rows.position_m[row])):
        raise ValueError("Picked vertex does not match an original sample")
    return pick
