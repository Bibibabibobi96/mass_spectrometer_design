"""Pair by identity, keeping full-population rates separate from paired residuals."""

from typing import NamedTuple

import numpy as np

from ..physics.quantities import immutable
from .population import Tally, tally


class ArrivalPairs(NamedTuple):
    population: Tally
    left: Tally
    right: Tally
    only_left_ids: np.ndarray
    only_right_ids: np.ndarray
    neither_ids: np.ndarray
    common_ids: np.ndarray
    weights: np.ndarray
    left_rows: np.ndarray
    right_rows: np.ndarray
    delta_time_s: np.ndarray

    def require_all(self):
        """For a reference check, even a missing zero-weight birth matters."""
        if len(self.common_ids) != self.population.count or not self.population.count:
            raise ValueError("逐粒子对照要求两组每个母粒子恰有一个事件")
        return self


def paired_arrivals(left, right) -> ArrivalPairs:
    """Compare the same measured crossing on the same births. Delta is right minus left."""
    left.require_recorded_window()
    right.require_recorded_window()
    if left.event_scope() != right.event_scope():
        raise ValueError("配对要求相同的有效面、方向和过面序号")
    source = left.source
    ids, w = source.particle_id, source.weight
    if len(ids) != len(right.source.particle_id):
        raise ValueError("配对要求完整的同一母群")
    same_order = source is right.source or np.array_equal(ids, right.source.particle_id)
    source.require_same_births(right.source if same_order else right.source.batch(ids))

    def indices(obs):
        if obs.selected_crossing is None and np.any(obs.crossing > 1):
            raise ValueError("存在重复穿面，须先选定同一过面序号")
        rows = obs.parent_rows
        if obs is right and not same_order:
            rows = source.rows_for(obs.particle_id, coverage="subset")
        index = np.full(len(ids), -1, dtype=np.intp)
        index[rows] = np.arange(len(rows))
        return index

    a, b = indices(left), indices(right)
    hit_a, hit_b = a >= 0, b >= 0
    common = hit_a & hit_b
    i, j = a[common], b[common]
    return ArrivalPairs(tally(w), tally(w[hit_a]), tally(w[hit_b]),
                        immutable(ids[hit_a & ~hit_b]), immutable(ids[hit_b & ~hit_a]),
                        immutable(ids[~hit_a & ~hit_b]), immutable(ids[common]), immutable(w[common]),
                        immutable(i), immutable(j), immutable(right.time_s[j] - left.time_s[i]))


def event_sequence(obs):
    """Canonical row order and event keys within one recording, without claiming physical equivalence."""
    obs.require_recorded_window()
    keys = [(pid, obs.planes[p].key, d, k)
            for pid, p, d, k in zip(obs.particle_id, obs.plane_index, obs.direction, obs.crossing, strict=True)]
    indices = sorted(range(len(keys)), key=lambda i: (obs.particle_id[i], obs.time_s[i], keys[i]))
    return indices, [keys[i] for i in indices]
