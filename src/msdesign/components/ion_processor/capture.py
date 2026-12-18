"""占据触发、捕获与引出判据。"""

from typing import NamedTuple

import numpy as np

from ...analysis.comparison import compare_members
from ...analysis.population import Tally, occupancy, tally
from ...fields.timing import Action, Control, Trigger
from ...physics.quantities import array64, real64, vector
from ...physics.species import ELEMENTARY_CHARGE_C


def capture_control(snapshots, *, window_s, capture_mask, instance):
    """The retrospective optimum fixes the first quench. Relative actions follow from wiring."""
    t, region = occupancy_trigger(snapshots, window_s=window_s, capture_mask=capture_mask)
    control = None
    if t is not None:
        last = snapshots.time_s[snapshots.time_s <= window_s[1]][-1]
        control = Control(Trigger("retrospective", t, last), (Action((instance, "lp_primary"), t, t),))
    return control, region


def occupancy_trigger(snapshots, *, window_s, capture_mask):
    """Pick earliest maximal positive weighted occupancy on a complete candidate grid."""
    start, stop = vector(window_s, 2)
    time = snapshots.time_s
    window = (time >= start) & (time <= stop)
    if stop < start or not window.any():
        raise ValueError("占据选择窗口无效或没有候选时刻")
    region = occupancy(snapshots, mask=capture_mask)
    counts, weighted = region.counts, region.weights
    if np.isnan(counts[window]).any():
        raise ValueError("占据候选时刻有缺测，无法确定触发时间")
    candidates = np.flatnonzero(window & (weighted > 0))
    trigger = None if not candidates.size else float(time[candidates[np.argmax(weighted[candidates])]])
    return trigger, region


class CaptureOutcomes(NamedTuple):
    population: Tally
    captured: Tally
    extracted: Tally
    both: Tally

    @property
    def capture_fraction(self):
        return self.captured.weight_ratio_to(self.population)

    @property
    def extraction_fraction(self):
        return self.extracted.weight_ratio_to(self.population)

    @property
    def conditional_extraction_fraction(self):
        return self.both.weight_ratio_to(self.captured)


def outcomes(source, *, captured_ids, extracted_ids, capture_axial_m=None, hp_interval_m=None) -> CaptureOutcomes:
    """Count capture and extraction from the original release.

    With positions, keep capture events in the closed HP interval. When both
    position inputs are omitted, captured_ids must already meet that condition.
    """
    source.require_population()
    if capture_axial_m is not None or hp_interval_m is not None:
        captured = source.rows_for(captured_ids, coverage="subset")
        axial = array64(capture_axial_m)
        if axial.shape != captured.shape or hp_interval_m is None:
            raise ValueError("HP 捕获需要相应的有限轴坐标和边界")
        start, end = vector(hp_interval_m, 2)
        if start >= end:
            raise ValueError("HP 轴向边界无效")
        captured_ids = source.particle_id[captured[(start <= axial) & (axial <= end)]]
    groups = compare_members(source, left_ids=captured_ids, right_ids=extracted_ids)
    return CaptureOutcomes(groups.population, groups.left, groups.right, tally(groups.weights))


def functional_checks(metrics, acceptance, *, hp_mean_energy_j, axial_sigma_m, extraction_energy_j,
                      pre_extraction_axial_m=None, lp_interval_m=None):
    """Evaluate six conditions. Capture IDs must have passed the closed HP interval."""
    hp_mean_energy_j, axial_sigma_m, extraction_energy_j = (
        None if v is None else real64(v) for v in (hp_mean_energy_j, axial_sigma_m, extraction_energy_j))
    if any(v is not None and v < 0 for v in (hp_mean_energy_j, axial_sigma_m, extraction_energy_j)):
        raise ValueError("动能和标准差须有限且非负")
    lp_occupation = None
    if pre_extraction_axial_m is not None:
        axial = array64(pre_extraction_axial_m)
        if axial.ndim != 1 or lp_interval_m is None:
            raise ValueError("LP 占据需要有限局部轴坐标和边界")
        start, end = vector(lp_interval_m, 2)
        if start >= end:
            raise ValueError("LP 轴向边界无效")
        lp_occupation = bool(axial.size and np.all((start < axial) & (axial < end)))
    capture, extraction = metrics.capture_fraction, metrics.extraction_fraction
    return {
        "capture": None if capture is None else capture >= acceptance["minimum_capture_fraction"],
        "extraction": None if extraction is None else extraction >= acceptance["minimum_extraction_fraction"],
        "hp_energy": None if hp_mean_energy_j is None else
        hp_mean_energy_j <= acceptance["max_hp_mean_kinetic_energy_ev"] * ELEMENTARY_CHARGE_C,
        "axial_sigma": None if axial_sigma_m is None else
        axial_sigma_m <= acceptance["max_pre_extraction_axial_sigma_mm"] / 1000,
        "lp_occupation": lp_occupation,
        "extraction_energy": None if extraction_energy_j is None else
        acceptance["minimum_extraction_mean_energy_ev"] * ELEMENTARY_CHARGE_C
        <= extraction_energy_j <= acceptance["maximum_extraction_mean_energy_ev"] * ELEMENTARY_CHARGE_C,
    }
