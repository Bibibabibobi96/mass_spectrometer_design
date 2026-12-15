"""使用固定母群的权重计算传输率。"""

import numpy as np

from ..tracing.observations import parent_indices
from ..tracing.terminal import TerminalReason


def transmission(source, obs) -> float:
    if not obs.complete or TerminalReason.DATA_MISSING in obs.terminal_reason:
        raise ValueError("传输率不可计算：观测覆盖不足")
    if len(source.particle_id) == 0:
        raise ValueError("传输率不可计算：母群为空")
    total = np.sum(source.weight)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("传输率不可计算：母群总权重无效")
    event_parents = parent_indices(source, obs)
    arrived = np.unique(event_parents[obs.event_mask()])
    return float(np.sum(source.weight[arrived]) / total)

