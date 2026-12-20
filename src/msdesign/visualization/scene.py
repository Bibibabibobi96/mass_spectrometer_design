"""Optional PyVista data for a script, an off-screen renderer or an embedded scene."""

import numpy as np

from .diagnostics import segments


def trajectory_mesh(track, *, max_gap_s):
    """One vertex per original sample, one polyline per uninterrupted interval."""
    import pyvista as pv

    lines = [np.r_[len(i), i] for i in segments(track, max_gap_s) if len(i) > 1]
    mesh = pv.PolyData(track.position_m, deep=True)
    if lines:
        mesh.lines = np.concatenate(lines)
    mesh.point_data["time_s"] = track.time_s.copy()
    mesh.point_data["particle_id"] = np.full(mesh.n_points, track.particle_id, dtype=np.int64)
    mesh.point_data["sample"] = np.arange(mesh.n_points)
    mesh.set_active_scalars(None)
    return mesh
