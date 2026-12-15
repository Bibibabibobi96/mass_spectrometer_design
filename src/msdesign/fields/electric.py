"""给定轴向场与空间覆盖。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AxialField:
    edges_m: np.ndarray
    ez_v_m: np.ndarray

    def __post_init__(self):
        edges = np.array(self.edges_m, dtype=np.float64)
        field = np.array(self.ez_v_m, dtype=np.float64)
        if (field.ndim != 1 or field.size == 0 or edges.shape != (field.size + 1,)
                or not np.isfinite(edges).all() or not np.isfinite(field).all()
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("轴向场需要递增的有限边界和每段一个有限场值")
        edges.setflags(write=False)
        field.setflags(write=False)
        object.__setattr__(self, "edges_m", edges)
        object.__setattr__(self, "ez_v_m", field)

