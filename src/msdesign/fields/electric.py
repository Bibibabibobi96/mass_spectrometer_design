"""给定轴向场与空间覆盖。"""

from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, immutable


@dataclass(frozen=True)
class AxialField:
    edges_m: np.ndarray
    ez_v_m: np.ndarray

    def __post_init__(self):
        edges = array64(self.edges_m)
        field = array64(self.ez_v_m)
        if (field.ndim != 1 or field.size == 0 or edges.shape != (field.size + 1,)
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("轴向场需要递增的有限边界和每段一个有限场值")
        object.__setattr__(self, "edges_m", immutable(edges))
        object.__setattr__(self, "ez_v_m", immutable(field))

