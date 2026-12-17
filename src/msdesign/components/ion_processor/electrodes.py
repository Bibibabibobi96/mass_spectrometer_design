"""IP wiring and trigger schedule. All drive times are absolute experiment seconds."""

from dataclasses import replace

from ...fields.drive import CubicRamp, DriveTable, PulseDrive, RFDrive, StaticDrive, SumDrive
from ...physics.quantities import real64


def electrode_drives(baseline, point, *, instance, quench_s):
    """Return E01–E15 and the extraction time. None keeps both RF pairs running."""
    electric, clock, schedule = (baseline[key] for key in ("electric", "clock", "schedule"))
    if electric["rf_quench_alignment"] != "requested_time":
        raise ValueError("仅支持 requested_time 射频淬灭对齐")
    epoch = real64(clock["epoch_us"]) / 1e6
    rf = RFDrive(real64(electric["rf_peak_to_peak_v"])/2, electric["rf_frequency_hz"],
                 clock["rf_phase_rad"], epoch, "cosine")
    guide = rf.with_amplitude_v(real64(electric["guide_rf_peak_to_peak_v"])/2)
    delay = real64(electric["rf_quench_delay_cycles"])
    if delay < 0:
        raise ValueError("淬灭延迟须非负")
    pulse_s = None
    if quench_s is not None:
        quench_s = real64(quench_s)
        pulse_s = real64(quench_s + delay/rf.frequency_hz)
        if delay and pulse_s <= quench_s:
            raise ValueError("实验时钟无法分辨淬灭与引出")

    capture, transfer, lift = (epoch + real64(schedule[k])/1e6 for k in
                               ("capture_end_us", "transfer_end_us", "lift_end_us"))
    if not capture <= transfer < lift:
        raise ValueError("捕获、输运与抬升时序无效")

    def change(before, after):
        initial = real64(point[before])
        return PulseDrive(real64(point[after])-initial, capture, None, initial)

    def kick(key):
        value = real64(point[key])
        return StaticDrive(0) if pulse_s is None else PulseDrive(value, pulse_s, None)

    guide_dc = StaticDrive(point["guide_offset_v"])
    hp = change("capture_hp_offset_v", "hp_transfer_offset_v")
    aux = change("hp_aux_capture_relative_v", "hp_aux_transfer_relative_v")
    lp = CubicRamp(transfer, lift, point["capture_lp_offset_v"], point["lift_v"])
    primary = replace(rf, stop_s=quench_s)
    secondary = replace(rf, polarity=-1, stop_s=pulse_s)
    pull, push = kick("extraction_pull_relative_v"), kick("extraction_push_relative_v")
    groups = (
        SumDrive((guide_dc, guide)), SumDrive((guide_dc, replace(guide, polarity=-1))),
        SumDrive((hp, rf)), SumDrive((hp, replace(rf, polarity=-1))),
        SumDrive((lp, primary, pull)), SumDrive((lp, primary, push)),
        SumDrive((lp, secondary, pull)), SumDrive((lp, secondary, push)),
        SumDrive((hp, aux)), SumDrive((lp, StaticDrive(point["lp_outer_relative_v"]))),
        SumDrive((lp, StaticDrive(point["lp_inner_relative_v"]))), StaticDrive(point["entrance_lens_v"]),
        SumDrive((lp, StaticDrive(point["end_lens_relative_v"]))),
        SumDrive((lp, kick("extraction_shield_relative_v"))), hp,
    )
    return DriveTable({(instance, f"E{i:02}"): d for i, d in enumerate(groups, 1)}), pulse_s
