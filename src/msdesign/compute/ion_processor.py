"""IP timing uses preflight occupancy. Replay from the same births."""

from dataclasses import dataclass

import numpy as np

from ..analysis.beam.population import occupancy
from ..components.ion_processor.capture import quench_candidates
from ..fields.timing import Control
from ..geometry.placement import Placement
from ..particles.release import ParticleRelease
from ..physics.quantities import array64, immutable, vector
from ..tracing.motion import PrefixCheck
from ..tracing.observations import Observation
from .replay import ReplayPass, ReplayBasis, replay
from .scan import scan


@dataclass(frozen=True, eq=False)
class CaptureReplay:
    source: ParticleRelease
    candidate_times_s: np.ndarray
    window_s: tuple[float, float]
    control: Control | None
    occupancy_count: np.ndarray
    occupancy_weight: np.ndarray
    peak_times_s: np.ndarray
    selected_ids: np.ndarray
    observation: Observation | None

    @property
    def trigger_s(self):
        return None if self.control is None else self.control.trigger.observed_s


def capture_replay(source, trace, *, window_s, **options):
    """Evaluate one control window from the original release."""
    if options.get("minimum_fraction") is not None:
        raise ValueError("Use capture_scan for multiple candidate times")
    return capture_scan(source, trace, windows_s=(window_s,), **options)[0]


def capture_scan(source, trace, *, basis: ReplayBasis, instance, candidate_times_s, windows_s,
                 in_capture_region, position_atol_m, velocity_atol_m_s, required_prefix_keys,
                 placement: Placement, preflight: ReplayPass | None = None, time_atol_s=0.,
                 resolve_drives=None, minimum_fraction=None, timing=None, rf=None, latency_s=0.):
    """One preflight and occupancy grid, one replay per distinct physical action."""
    windows = tuple(vector(w, 2) for w in windows_s)
    if not windows:
        return ()
    if type(basis) is not ReplayBasis:
        raise ValueError("Specify common motion basis before preflight")
    if type(instance) is not str or not instance.strip() or type(placement) is not Placement:
        raise ValueError("Specify installed instance and placement")
    times = immutable(array64(candidate_times_s))
    if times.ndim != 1 or not times.size or np.any(times[1:] <= times[:-1]):
        raise ValueError("Specify increasing candidate times before preflight")
    if any(not np.any((start <= times) & (times <= stop)) for start, stop in windows):
        raise ValueError("No candidates in occupancy window")
    check = PrefixCheck(source, required_prefix_keys, position_atol_m, velocity_atol_m_s, time_atol_s)
    if preflight is None:
        preflight = trace(source, controls=())
    preflight.require(source, basis, drives=None if resolve_drives is None else resolve_drives(()))
    if preflight.snapshots is None:
        raise ValueError("Missing preflight samples")
    grid = preflight.snapshots.at_times(times)
    local = placement.local_position(grid.position_m, allow_absent=True)
    region = occupancy(grid, mask=in_capture_region(local))
    choices = []
    for window in windows:
        controls, peaks = quench_candidates(region, window_s=window, instance=instance,
                                           minimum_fraction=minimum_fraction, timing=timing,
                                           rf=rf, latency_s=latency_s)
        choices.extend((control, window, peaks) for control in controls or (None,))
    representatives = {}

    def effective(control):
        if control is None:
            return None
        first = representatives.setdefault(control.actions, control)
        if first != control and resolve_drives is not None and resolve_drives((first,)) != resolve_drives((control,)):
            raise ValueError("Changing statistics window changed drives for identical capture action")
        return first

    def measure(control, *, fresh):
        if control is None:
            return None
        result = replay(trace, preflight, control, basis=basis, check=check, resolve_drives=resolve_drives)
        return result.observation

    selected = {}
    results = []
    for row in scan((item[0] for item in choices), measure, resolve=effective):
        control, window, peaks = choices[row.position]
        t = control.trigger.observed_s if control else None
        if t not in selected:
            selected[t] = source.particle_id[:0] if t is None else immutable(region.ids_at(t))
        results.append(CaptureReplay(source, times, window, control, region.counts,
                                     region.weights, peaks, selected[t], row.result))
    return tuple(results)
