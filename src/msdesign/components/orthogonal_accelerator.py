"""正交加速器的二区轴向场。"""

import numpy as np

from ..fields.electric import AxialField


def two_zone_field(*, gaps_m, potentials_v, drift_m):
    first, second = gaps_m
    left, middle, right = potentials_v
    values = np.asarray([first, second, left, middle, right, drift_m], dtype=np.float64)
    if not np.isfinite(values).all() or min(first, second) <= 0 or drift_m < 0:
        raise ValueError("电势须有限，加速间距须为正，漂移距离须为非负")
    edges = [0.0, first, first + second]
    field = [(left - middle) / first, (middle - right) / second]
    if drift_m > 0:
        edges.append(first + second + drift_m)
        field.append(0.0)
    return AxialField(edges, field)

