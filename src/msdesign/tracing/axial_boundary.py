"""Choose the outgoing interval at birth or when a resting particle is released."""

import numpy as np


def launch_zone(edges, z, vz, acceleration):
    """Outside indices denote immediate exits. Never guess a side at a discontinuity."""
    right = int(np.searchsorted(edges, z, side="right")) - 1
    if right < 0 or edges[right] != z or vz > 0:
        return right
    left = right - 1
    if vz < 0:
        return left
    if left < 0:
        return left if acceleration(right) < 0 else right
    if right == len(edges) - 1:
        return right if acceleration(left) > 0 else left
    sign = np.sign(acceleration(left))
    if sign != np.sign(acceleration(right)):
        raise ValueError("场段交界处轴向静止，两侧加速度方向不一致，无法确定出发方向")
    return left if sign < 0 else right
