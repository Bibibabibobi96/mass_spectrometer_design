"""IP 选时只依赖预飞占据。正式追踪从相同出生重放。"""

from dataclasses import dataclass

import numpy as np

from ..components.ion_processor.capture import capture_control
from ..fields.timing import Control
from ..particles.release import ParticleRelease
from ..physics.quantities import array64, immutable, vector
from ..tracing.motion import PrefixCheck
from ..tracing.observations import Observation
from .replay import ReplayPass, ReplayBasis, replay


@dataclass(frozen=True, eq=False)
class CaptureReplay:
    source: ParticleRelease
    candidate_times_s: np.ndarray
    window_s: tuple[float, float]
    control: Control | None
    occupancy_count: np.ndarray
    occupancy_weight: np.ndarray
    selected_ids: np.ndarray
    observation: Observation | None

    @property
    def trigger_s(self):
        return None if self.control is None else self.control.trigger.observed_s


def capture_replay(source, trace, *, basis: ReplayBasis, instance, candidate_times_s, window_s,
                   in_capture_region, position_atol_m, velocity_atol_m_s, required_prefix_keys,
                   preflight: ReplayPass | None = None, time_atol_s=0.):
    """Select from complete observations, then replay once with a fixed decision."""
    if type(basis) is not ReplayBasis:
        raise ValueError("须在预飞前明确共同运动依据")
    if type(instance) is not str or not instance.strip():
        raise ValueError("须指定安装实例")
    times = immutable(array64(candidate_times_s))
    if times.ndim != 1 or not times.size or np.any(times[1:] <= times[:-1]):
        raise ValueError("须在预飞前指定严格递增的候选时刻")
    window = vector(window_s, 2)
    if not np.any((window[0] <= times) & (times <= window[1])):
        raise ValueError("占据选择窗口内没有候选时刻")
    check = PrefixCheck(source, required_prefix_keys, position_atol_m, velocity_atol_m_s, time_atol_s)
    if preflight is None:
        preflight = trace(source, controls=())
    preflight.require(source, basis)
    if preflight.snapshots is None:
        raise ValueError("缺少预飞采样")
    grid = preflight.snapshots.at_times(times)
    control, region = capture_control(
        grid, window_s=window, capture_mask=in_capture_region(grid.position_m), instance=instance)
    observation = None
    selected = source.particle_id[:0]
    if control is not None:
        selected = region.ids_at(control.trigger.observed_s)
        observation = replay(trace, preflight, control, basis=basis, check=check).observation
    return CaptureReplay(source, times, window, control, region.counts, region.weights, immutable(selected), observation)
