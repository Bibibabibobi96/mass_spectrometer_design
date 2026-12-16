"""IP electrode drive and judgments for the prescribed-bath reference."""

import hashlib
import json

import numpy as np

from ...particles import ids
from ...physics import ELEMENTARY_CHARGE_C


def electrode_voltages_v(baseline, point, time_s, *, quench_s):
    """Return voltages in the old E01–E15 order on the experiment clock.

    The historical Vpp setting describes each electrode's peak-to-peak swing.
    Opposite groups are antiphase, so their differential swing is twice Vpp.
    None disables both quench and pulse while preserving the DC schedule.
    """
    electric, clock, schedule = (baseline[key] for key in ("electric", "clock", "schedule"))
    frequency = electric["rf_frequency_hz"]
    if electric["rf_quench_alignment"] != "requested_time":
        raise ValueError("仅支持 requested_time 射频淬灭对齐")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("射频频率须有限且为正")
    rf_settings = [electric[key] for key in ("rf_peak_to_peak_v", "guide_rf_peak_to_peak_v",
                                              "rf_quench_delay_cycles")]
    if not np.isfinite(rf_settings).all() or min(rf_settings) < 0:
        raise ValueError("峰峰电压和淬灭延迟须有限且非负")
    if not np.isfinite(time_s) or (quench_s is not None and not np.isfinite(quench_s)):
        raise ValueError("电极时钟须有限")
    relative_s = time_s - clock["epoch_us"] * 1e-6
    phase = np.cos(2 * np.pi * frequency * relative_s + clock["rf_phase_rad"])
    rf = electric["rf_peak_to_peak_v"] * phase / 2
    guide = electric["guide_rf_peak_to_peak_v"] * phase / 2
    capture_s, transfer_s, lift_s = (
        float(schedule[key]) / 1e6 for key in ("capture_end_us", "transfer_end_us", "lift_end_us")
    )
    if not np.isfinite([capture_s, transfer_s, lift_s]).all() or not capture_s <= transfer_s < lift_s:
        raise ValueError("捕获、输运与抬升时序无效")
    transferred = relative_s >= capture_s
    hp = point["hp_transfer_offset_v" if transferred else "capture_hp_offset_v"]
    u = np.clip((relative_s - transfer_s) / (lift_s - transfer_s), 0, 1)
    lp = point["capture_lp_offset_v"]
    lp += (point["lift_v"] - lp) * (u * u * (3 - 2 * u))
    pulsed = quench_s is not None and time_s >= quench_s + electric["rf_quench_delay_cycles"] / frequency
    primary = 0 if quench_s is not None and time_s >= quench_s else rf
    pull, push = point["extraction_pull_relative_v"], point["extraction_push_relative_v"]
    guide_dc = point["guide_offset_v"]
    return np.array([guide_dc + guide, guide_dc - guide, hp + rf, hp - rf,
                     lp + (pull if pulsed else primary), lp + (push if pulsed else primary),
                     lp + (pull if pulsed else -rf), lp + (push if pulsed else -rf),
                     hp + point["hp_aux_transfer_relative_v" if transferred else "hp_aux_capture_relative_v"],
                     lp + point["lp_outer_relative_v"], lp + point["lp_inner_relative_v"],
                     point["entrance_lens_v"], lp + point["end_lens_relative_v"],
                     lp + (point["extraction_shield_relative_v"] if pulsed else 0), hp],
                    dtype=np.float64)


electrode_voltage = electrode_voltages_v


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


def particle_rng(seed, particle_id, process):
    """Independent PCG64 stream keyed by experiment, original ID and process."""
    if not isinstance(process, str) or not process:
        raise ValueError("随机过程须有稳定名称")
    stable_id = int(ids([particle_id])[0])
    seed = int(ids([seed])[0])
    key = json.dumps([seed, stable_id, process], ensure_ascii=False).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(key).digest(), "big")
    return np.random.Generator(np.random.PCG64(entropy))


def occupancy_trigger(source, position_m, time_s, *, window_s, in_capture_region):
    """Pick earliest maximal positive weighted occupancy on a complete sample grid.

    Rows are candidate times and columns retain source order. NaN triplets
    indicate a particle absent at that instant. The caller must establish
    coverage, including distinguishing absence from missing observations.
    """
    time = np.asarray(time_s, dtype=np.float64)
    position = np.asarray(position_m, dtype=np.float64)
    if (time.ndim != 1 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)
            or position.shape != (len(time), len(source.particle_id), 3)):
        raise ValueError("占据采样须按共同时间与原母群排列")
    start, stop = window_s
    if not np.isfinite(window_s).all() or stop < start:
        raise ValueError("占据选择窗口无效")
    known = np.isfinite(position).all(axis=-1)
    if np.any(~known & ~np.isnan(position).all(axis=-1)):
        raise ValueError("缺位只能用完整 NaN 三元组表示")
    if np.any(known & (time[:, None] < source.time_s)):
        raise ValueError("占据采样早于出生")
    capture = np.asarray(in_capture_region(position))
    if capture.shape != known.shape or capture.dtype != np.bool_:
        raise ValueError("占据区域须为每个样本提供布尔判定")
    inside = known & capture
    weighted = inside @ source.weight
    candidates = np.flatnonzero((time >= start) & (time <= stop) & (weighted > 0))
    trigger = None if not candidates.size else float(time[candidates[np.argmax(weighted[candidates])]])
    return trigger, inside.sum(axis=1), weighted


def outcomes(source, *, captured_ids, extracted_ids, capture_axial_m=None, hp_interval_m=None):
    """Count capture and extraction from the original release.

    With positions, keep capture events in the closed HP interval. When both
    position inputs are omitted, captured_ids must already meet that condition.
    """
    parent = set(source.particle_id)
    capture_rows, extraction_rows = ids(captured_ids), ids(extracted_ids)
    captured, extracted = set(capture_rows), set(extraction_rows)
    if len(capture_rows) != len(captured) or len(extraction_rows) != len(extracted):
        raise ValueError("每个粒子在每个阶段只应计一次")
    if not (captured | extracted) <= parent:
        raise ValueError("捕获及引出 ID 须属于原母群")
    if capture_axial_m is not None or hp_interval_m is not None:
        axial = np.asarray(capture_axial_m, dtype=np.float64)
        if axial.shape != capture_rows.shape or not np.isfinite(axial).all() or hp_interval_m is None:
            raise ValueError("HP 捕获需要相应的有限轴坐标和边界")
        start, end = hp_interval_m
        if not np.isfinite([start, end]).all() or start >= end:
            raise ValueError("HP 轴向边界无效")
        captured = set(capture_rows[(start <= axial) & (axial <= end)])
    counts = len(parent), len(captured), len(extracted)
    masks = [np.isin(source.particle_id, list(group)) for group in (captured, extracted)]
    weights = float(source.weight.sum()), *(float(source.weight[mask].sum()) for mask in masks)

    def fractions(totals, both):
        population, capture, extraction = totals
        return (capture / population if population else None,
                extraction / population if population else None,
                both / capture if capture else None)

    return {"counts": counts, "weights": weights, "fractions": fractions(counts, len(captured & extracted)),
            "weighted_fractions": fractions(weights, float(source.weight[masks[0] & masks[1]].sum()))}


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
