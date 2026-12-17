"""Clock and frame checks for the RF–IP–MR research."""

import numpy as np

from ...geometry.placement import Placement


IP_COMPATIBLE_FRAME = Placement([[0, 0, -1], [1, 0, 0], [0, -1, 0]], [0, 0, 0.0098])


def ordered_arrivals(source, observation, selections):
    """Count first directed crossings of the interfaces in one continuous flight."""
    observation.require_recorded_window()
    observation.source.require_same_births(source)
    last = source.time_s
    counts = []
    for selection in selections:
        selected = observation.select(crossing=1, **selection)
        rows = selected.parent_rows
        if not np.all(selected.time_s >= last[rows]):
            raise ValueError("缺少上游事件或时序反向")
        last = np.full_like(last, np.nan)
        last[rows] = selected.time_s
        counts.append(len(rows))
    return tuple(counts)
