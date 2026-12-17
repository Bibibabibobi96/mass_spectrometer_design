"""使用固定母群的权重计算传输率和终态分布。"""

from collections import defaultdict
from math import fsum
from typing import NamedTuple

import numpy as np

from ..tracing.terminal import Attribution, BoundaryKind, Loss, ParticleStatus, StopReason


class TerminalCount(NamedTuple):
    status: ParticleStatus
    reason: StopReason
    loss: Loss | None
    kind: BoundaryKind | None
    target: tuple[str, str] | None
    basis: Attribution | None
    reflected: bool
    count: int
    weight: float


def terminal_counts(obs):
    """One contribution per birth. A reflected or departed particle can still be active."""
    groups = defaultdict(list)
    for end, weight in zip(obs.ends, obs.source.weight, strict=True):
        groups[end.outcome].append(weight)
    return tuple(TerminalCount(*key, len(values), fsum(values)) for key, values in groups.items())


def transmission(source, obs) -> float:
    """Weighted arrival fraction over the complete recorded observation window."""
    return _transmission(source, obs, final=False)


def final_transmission(source, obs) -> float:
    """Weighted eventual arrival fraction when every positive-weight outcome is known."""
    return _transmission(source, obs, final=True)


def _transmission(source, obs, *, final):
    obs.require_recorded_window()
    if len(source.particle_id) == 0:
        raise ValueError("传输率不可计算：母群为空")
    total = np.sum(source.weight)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("传输率不可计算：母群总权重无效")
    obs.source.require_same_births(source)
    arrived = np.unique(obs.parent_rows[obs.event_mask()])
    if final:
        # A stop at another plane, domain exit or contact alone cannot rule out arrival.
        unresolved = np.fromiter((end.loss is None for end in obs.ends), bool) & (source.weight > 0)
        unresolved[arrived] = False
        if np.any(unresolved):
            i = np.argmax(unresolved)
            raise ValueError(f"最终传输率不可计算：仍有粒子结局未知，例如 ID {source.particle_id[i]} "
                             f"未见目标事件，终止标记为 {obs.ends[i].reason.value}")
    return float(np.sum(source.weight[arrived]) / total)

