"""E01–E15 电极在实验时钟上的电压。"""

import numpy as np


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
