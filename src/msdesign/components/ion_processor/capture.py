"""气浴区域、占据触发、捕获与引出判据。"""

from math import fsum

import numpy as np

from ...physics.quantities import array64, vector
from ...physics.species import ELEMENTARY_CHARGE_C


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


def occupancy_trigger(source, position_m, time_s, *, particle_ids, window_s, in_capture_region):
    """Pick earliest maximal positive weighted occupancy on a complete sample grid.

    Rows are candidate times. Column IDs must cover the original release. NaN triplets
    indicate a particle absent at that instant. The caller must establish
    coverage, including distinguishing absence from missing observations.
    """
    time = array64(time_s)
    position = array64(position_m, allow_missing=True)
    rows = source.rows_for(particle_ids, coverage="complete")
    if (time.ndim != 1 or np.any(np.diff(time) <= 0)
            or position.shape != (len(time), len(rows), 3)):
        raise ValueError("占据采样须按共同时间与原母群排列")
    start, stop = vector(window_s, 2)
    if stop < start:
        raise ValueError("占据选择窗口无效")
    known = np.isfinite(position).all(axis=-1)
    if np.any(~known & ~np.isnan(position).all(axis=-1)):
        raise ValueError("缺位只能用完整 NaN 三元组表示")
    if np.any(known & (time[:, None] < source.time_s[rows])):
        raise ValueError("占据采样早于出生")
    capture = np.asarray(in_capture_region(position))
    if capture.shape != known.shape or capture.dtype != np.bool_:
        raise ValueError("占据区域须为每个样本提供布尔判定")
    inside = known & capture
    counts = inside.sum(axis=1)
    weights = source.weight[rows]
    # A rounded dot product can break a tie when two sample columns swap.
    if len(weights) and np.all(weights == weights[0]):
        weighted = counts * weights[0]
    else:
        weighted = np.array([fsum(weights[mask]) for mask in inside])
    candidates = np.flatnonzero((time >= start) & (time <= stop) & (weighted > 0))
    trigger = None if not candidates.size else float(time[candidates[np.argmax(weighted[candidates])]])
    return trigger, counts, weighted


def outcomes(source, *, captured_ids, extracted_ids, capture_axial_m=None, hp_interval_m=None):
    """Count capture and extraction from the original release.

    With positions, keep capture events in the closed HP interval. When both
    position inputs are omitted, captured_ids must already meet that condition.
    """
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
    counts = len(source.particle_id), len(captured), len(extracted)
    weights = float(source.weight.sum()), *(float(source.weight[rows].sum()) for rows in (captured, extracted))

    def fractions(totals, both):
        population, capture, extraction = totals
        return (capture / population if population else None,
                extraction / population if population else None,
                both / capture if capture else None)

    return {"counts": counts, "weights": weights, "fractions": fractions(counts, len(both)),
            "weighted_fractions": fractions(weights, float(source.weight[both].sum()))}


def functional_checks(metrics, acceptance, *, hp_mean_energy_j, axial_sigma_m, extraction_energy_j,
                      pre_extraction_axial_m=None, lp_interval_m=None):
    """Evaluate six conditions. Capture IDs must have passed the closed HP interval."""
    for value in (hp_mean_energy_j, axial_sigma_m, extraction_energy_j):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError("动能和标准差须有限且非负")
    lp_occupation = None
    if pre_extraction_axial_m is not None:
        axial = np.asarray(pre_extraction_axial_m, dtype=np.float64)
        if axial.ndim != 1 or not np.isfinite(axial).all() or lp_interval_m is None:
            raise ValueError("LP 占据需要有限局部轴坐标和边界")
        start, end = lp_interval_m
        if not np.isfinite([start, end]).all() or start >= end:
            raise ValueError("LP 轴向边界无效")
        lp_occupation = bool(axial.size and np.all((start < axial) & (axial < end)))
    capture, extraction, _ = metrics["fractions"]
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
