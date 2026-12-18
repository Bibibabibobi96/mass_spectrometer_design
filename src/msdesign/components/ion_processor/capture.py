"""气浴区域、占据触发、捕获与引出判据。"""

from math import fsum
from typing import NamedTuple

import numpy as np

from ...analysis.population import Tally, tally
from ...fields.timing import Action, Control, Trigger
from ...physics.quantities import array64, real64, vector
from ...physics.species import ELEMENTARY_CHARGE_C
from ...tracing.snapshots import SampleStatus


def region(position_m, *, guide_end_m, hp_end_m, radius_m, query_min_m, query_max_m):
    position = np.asarray(position_m, dtype=np.float64)
    bounds = (position >= query_min_m) & (position <= query_max_m)
    valid = np.all(bounds, axis=-1)
    transverse = np.all(np.abs(position[..., 1:]) < radius_m, axis=-1)
    x = position[..., 0]
    return np.select(
        [~valid, transverse & (x >= hp_end_m), transverse & (x >= guide_end_m)],
        ["unavailable", "lp", "hp"], default="vacuum",
    )


def capture_control(snapshots, *, window_s, capture_mask, instance):
    """The retrospective optimum fixes the first quench. Relative actions follow from wiring."""
    t, count, weight = occupancy_trigger(snapshots, window_s=window_s, capture_mask=capture_mask)
    control = None
    if t is not None:
        last = snapshots.time_s[snapshots.time_s <= window_s[1]][-1]
        control = Control(Trigger("retrospective", t, last), (Action((instance, "lp_primary"), t, t),))
    return control, count, weight


def occupancy_trigger(snapshots, *, window_s, capture_mask):
    """Pick earliest maximal positive weighted occupancy on a complete candidate grid."""
    start, stop = vector(window_s, 2)
    time = snapshots.time_s
    window = (time >= start) & (time <= stop)
    if stop < start or not window.any():
        raise ValueError("占据选择窗口无效或没有候选时刻")
    status = snapshots.status
    if np.any(status[window] == SampleStatus.MISSING):
        raise ValueError("占据候选时刻有缺测，无法确定触发时间")
    capture = np.asarray(capture_mask)
    if capture.shape != status.shape or capture.dtype != np.bool_:
        raise ValueError("占据区域须为每个样本提供布尔判定")
    inside = (status == SampleStatus.PRESENT) & capture
    counts = inside.sum(axis=1)
    snapshots.source.require_population()
    weights = snapshots.source.weight[snapshots.parent_rows]
    # A rounded dot product can break a tie when two sample columns swap.
    if len(weights) and np.all(weights == weights[0]):
        weighted = counts * weights[0]
    else:
        weighted = np.array([fsum(weights[mask]) for mask in inside])
    if np.any(status == SampleStatus.MISSING):
        missing = np.any(status == SampleStatus.MISSING, axis=1)
        counts = np.where(missing, np.nan, counts)
        weighted = np.where(missing, np.nan, weighted)
    candidates = np.flatnonzero(window & (weighted > 0))
    trigger = None if not candidates.size else float(time[candidates[np.argmax(weighted[candidates])]])
    return trigger, counts, weighted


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
    captured = source.rows_for(captured_ids, coverage="subset")
    extracted = source.rows_for(extracted_ids, coverage="subset")
    if capture_axial_m is not None or hp_interval_m is not None:
        axial = array64(capture_axial_m)
        if axial.shape != captured.shape or hp_interval_m is None:
            raise ValueError("HP 捕获需要相应的有限轴坐标和边界")
        start, end = vector(hp_interval_m, 2)
        if start >= end:
            raise ValueError("HP 轴向边界无效")
        captured = captured[(start <= axial) & (axial <= end)]
    both = np.intersect1d(captured, extracted, assume_unique=True)
    return CaptureOutcomes(tally(source.weight), tally(source.weight[captured]),
                           tally(source.weight[extracted]), tally(source.weight[both]))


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
