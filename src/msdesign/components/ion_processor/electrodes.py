"""E01–E15 电极在实验时钟上的电压。"""

import numpy as np

from ...physics.quantities import real64


def electrode_voltages_v(baseline, point, time_s, *, quench_s):
    """Return voltages in the old E01–E15 order on the experiment clock.

    The historical Vpp setting describes each electrode's peak-to-peak swing.
    Opposite groups are antiphase, so their differential swing is twice Vpp.
    None disables both quench and pulse while preserving the DC schedule.
    """
    electric, clock, schedule = (baseline[key] for key in ("electric", "clock", "schedule"))
    frequency = real64(electric["rf_frequency_hz"])
    if electric["rf_quench_alignment"] != "requested_time":
        raise ValueError("仅支持 requested_time 射频淬灭对齐")
    if frequency <= 0:
        raise ValueError("射频频率须有限且为正")
    rf_vpp, guide_vpp, delay_cycles = (
        real64(electric[key]) for key in ("rf_peak_to_peak_v", "guide_rf_peak_to_peak_v",
                                          "rf_quench_delay_cycles")
    )
    if min(rf_vpp, guide_vpp, delay_cycles) < 0:
        raise ValueError("峰峰电压和淬灭延迟须有限且非负")
    time_s = real64(time_s)
    quench_s = None if quench_s is None else real64(quench_s)
    relative_s = time_s - real64(clock["epoch_us"]) * 1e-6
    phase = np.cos(2 * np.pi * frequency * relative_s + real64(clock["rf_phase_rad"]))
    rf = rf_vpp * phase / 2
    guide = guide_vpp * phase / 2
    capture_s, transfer_s, lift_s = (
        real64(schedule[key]) / 1e6 for key in ("capture_end_us", "transfer_end_us", "lift_end_us")
    )
    if not capture_s <= transfer_s < lift_s:
        raise ValueError("捕获、输运与抬升时序无效")
    transferred = relative_s >= capture_s

    def voltage(name):
        return real64(point[name])

    hp = voltage("hp_transfer_offset_v" if transferred else "capture_hp_offset_v")
    u = np.clip((relative_s - transfer_s) / (lift_s - transfer_s), 0, 1)
    lp = voltage("capture_lp_offset_v")
    lp += (voltage("lift_v") - lp) * (u * u * (3 - 2 * u))
    pulsed = quench_s is not None and time_s >= quench_s + delay_cycles / frequency
    primary = 0 if quench_s is not None and time_s >= quench_s else rf
    pull, push = voltage("extraction_pull_relative_v"), voltage("extraction_push_relative_v")
    guide_dc = voltage("guide_offset_v")
    return np.array([guide_dc + guide, guide_dc - guide, hp + rf, hp - rf,
                     lp + (pull if pulsed else primary), lp + (push if pulsed else primary),
                     lp + (pull if pulsed else -rf), lp + (push if pulsed else -rf),
                     hp + voltage("hp_aux_transfer_relative_v" if transferred else "hp_aux_capture_relative_v"),
                     lp + voltage("lp_outer_relative_v"), lp + voltage("lp_inner_relative_v"),
                     voltage("entrance_lens_v"), lp + voltage("end_lens_relative_v"),
                     lp + (voltage("extraction_shield_relative_v") if pulsed else 0), hp],
                    dtype=np.float64)
