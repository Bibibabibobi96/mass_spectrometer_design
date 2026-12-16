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
        # A stop at another plane, domain exit or contact alone cannot rule out arrival.
        unresolved = (np.asarray(obs.terminal_reason) != TerminalReason.LOST) & (source.weight > 0)
        unresolved[arrived] = False
        if np.any(unresolved):
            i = np.argmax(unresolved)
            raise ValueError(f"最终传输率不可计算：仍有粒子结局未知，例如 ID {source.particle_id[i]} "
                             f"未见目标事件，终止标记为 {obs.terminal_reason[i].value}")
    return float(np.sum(source.weight[arrived]) / total)

