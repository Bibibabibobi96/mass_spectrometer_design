"""使用固定母群的权重计算传输率。"""

import numpy as np

from ..tracing.observations import parent_indices
from ..tracing.terminal import TerminalReason


def transmission(source, obs) -> float:
    """Weighted arrival fraction over the complete recorded observation window."""
    return _transmission(source, obs, final=False)


def final_transmission(source, obs) -> float:
    """Weighted eventual arrival fraction when every positive-weight outcome is known."""
    return _transmission(source, obs, final=True)


def _transmission(source, obs, *, final):
    if not obs.complete or TerminalReason.DATA_MISSING in obs.terminal_reason:
        raise ValueError("传输率不可计算：观测覆盖不足")
    if len(source.particle_id) == 0:
        raise ValueError("传输率不可计算：母群为空")
    total = np.sum(source.weight)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("传输率不可计算：母群总权重无效")
    event_parents = parent_indices(source, obs, require_terminal_order=final)
    arrived = np.unique(event_parents[obs.event_mask()])
    if final:
        unresolved = np.isin(obs.terminal_reason, (TerminalReason.DURATION, TerminalReason.UNKNOWN))
        unresolved[arrived] = False
        if np.any(unresolved & (source.weight > 0)):
            raise ValueError("最终传输率不可计算：仍有粒子结局未知")
    return float(np.sum(source.weight[arrived]) / total)

