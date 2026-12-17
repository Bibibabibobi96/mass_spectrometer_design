"""Read the retained SIMION probe table in the requested order, in SI."""

import numpy as np

from ...physics.quantities import array64


def read_field_samples(work, points_m):
    points = array64(points_m)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("场采样需要有序的三维坐标")
    with (work / "field_samples.csv").open(encoding="ascii") as stream:
        if stream.readline().strip() != "x_mm,y_mm,z_mm,potential_v,ex_v_mm,ey_v_mm,ez_v_mm":
            raise ValueError("场采样的列或单位不符")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2, comments=None)
    if (rows.shape != (len(points), 7) or not np.isfinite(rows).all()
            or not np.allclose(rows[:, :3]*1e-3, points, rtol=0., atol=1e-15)):
        raise ValueError("SIMION 场采样缺失或坐标顺序不符")
    return rows[:, 3], rows[:, 4:]*1e3
