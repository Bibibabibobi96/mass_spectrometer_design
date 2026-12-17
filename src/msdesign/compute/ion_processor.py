"""IP 选时只依赖预飞占据。正式追踪从相同出生重放。"""

from dataclasses import dataclass

import numpy as np

from ..components.ion_processor.capture import occupancy_trigger
from ..particles.release import ParticleRelease
from ..physics.quantities import array64, immutable, vector
from ..tracing.motion import PrefixCheck
from ..tracing.observations import Observation
from ..tracing.snapshots import PositionSnapshots
from ..tracing.terminal import State


@dataclass(frozen=True, eq=False)
class CapturePass:
    source: ParticleRelease
    prefix: tuple[tuple[int, State], ...]
    occupancy: PositionSnapshots | None = None
    observation: Observation | None = None

    def __post_init__(self):
        object.__setattr__(self, "prefix", tuple((pid, state) for pid, state in self.prefix))
        for data in (self.occupancy, self.observation):
            if data is not None:
                self.source.require_same_births(data.source)


@dataclass(frozen=True, eq=False)
class CaptureReplay:
    source: ParticleRelease
    candidate_times_s: np.ndarray
    window_s: tuple[float, float]
    trigger_s: float | None
    occupancy_count: np.ndarray
    occupancy_weight: np.ndarray
    observation: Observation | None


def capture_replay(source, trace, *, candidate_times_s, window_s, in_capture_region,
                   position_atol_m, velocity_atol_m_s, required_prefix_keys):
    """Call the same tracing operation with no quench, then with the measured trigger."""
    times = immutable(array64(candidate_times_s))
    if times.ndim != 1 or not times.size or np.any(times[1:] <= times[:-1]):
        raise ValueError("须在预飞前指定严格递增的候选时刻")
    window = vector(window_s, 2)
    if not np.any((window[0] <= times) & (times <= window[1])):
        raise ValueError("占据选择窗口内没有候选时刻")
    check = PrefixCheck(source, required_prefix_keys, position_atol_m, velocity_atol_m_s)
    def flight(trigger):
        result = trace(source, quench_s=trigger)
        if not isinstance(result, CapturePass):
            raise ValueError("追踪回调须交付 CapturePass")
        source.require_same_births(result.source)
        return result

    preflight = flight(None)
    grid = preflight.occupancy
    if grid is None or not np.array_equal(grid.time_s, times):
        raise ValueError("预飞采样未覆盖指定的完整候选时刻")
    trigger, count, weight = occupancy_trigger(
        grid, window_s=window, capture_mask=in_capture_region(grid.position_m))
    observation = None
    if trigger is not None:
        compare = check.against(preflight.prefix, before_s=trigger)
        del preflight, grid
        formal = flight(trigger)
        compare(formal.prefix)
        observation = formal.observation
    return CaptureReplay(source, times, window, trigger, immutable(count), immutable(weight), observation)
