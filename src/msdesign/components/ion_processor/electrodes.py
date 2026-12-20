"""IP wiring and trigger schedule. All drive times are absolute experiment seconds."""

from dataclasses import replace

from ...fields.drive import PulseDrive, RFDrive, Ramp, StaticDrive
from ...fields.timing import Timing
from ...fields.wiring import Connection, DriveTable
from ...physics.quantities import real64


def electrode_drives(baseline, point, *, instance, quench_s):
    """Return E01–E15 and the extraction time. None keeps both RF pairs running."""
    electric, clock, schedule = (baseline[key] for key in ("electric", "clock", "schedule"))
    if electric["rf_quench_alignment"] != "requested_time":
        raise ValueError("Only requested_time RF quench alignment supported")
    epoch = real64(clock["epoch_us"]) / 1e6
    rf = RFDrive.from_peak_to_peak(electric["rf_peak_to_peak_v"], electric["rf_frequency_hz"],
                                     measurement="single", phase_rad=clock["rf_phase_rad"],
                                     time_zero_s=epoch, waveform="cosine")
    guide = rf.with_amplitude_v(real64(electric["guide_rf_peak_to_peak_v"])/2)
    timing = Timing(oscillator=(instance, "lp_primary"), cycles=electric["rf_quench_delay_cycles"])
    primary = replace(rf, stop_s=quench_s)
    pulse_s = None if quench_s is None else timing.after(quench_s, {timing.oscillator: primary})

    capture, transfer, lift = (epoch + real64(schedule[k])/1e6 for k in
                               ("capture_end_us", "transfer_end_us", "lift_end_us"))
    if not capture <= transfer < lift:
        raise ValueError("Invalid capture, transfer or lift timing")

    def change(before, after):
        initial = real64(point[before])
        return PulseDrive(real64(point[after])-initial, capture, None, initial)

    def kick(key):
        value = real64(point[key])
        return StaticDrive(0) if pulse_s is None else PulseDrive(value, pulse_s, None)

    inputs = {
        "guide": guide, "hp_rf": rf, "lp_primary": primary, "lp_secondary": replace(rf, stop_s=pulse_s),
        "hp": change("capture_hp_offset_v", "hp_transfer_offset_v"),
        "aux": change("hp_aux_capture_relative_v", "hp_aux_transfer_relative_v"),
        "lp": Ramp(transfer, lift, point["capture_lp_offset_v"], point["lift_v"], "cubic"),
        "pull": kick("extraction_pull_relative_v"), "push": kick("extraction_push_relative_v"),
        "shield": kick("extraction_shield_relative_v"),
    }

    def row(offset=0., **gains):
        return Connection(offset, {(instance, k): v for k, v in gains.items()})

    groups = (
        row(point["guide_offset_v"], guide=1), row(point["guide_offset_v"], guide=-1),
        row(hp=1, hp_rf=1), row(hp=1, hp_rf=-1),
        row(lp=1, lp_primary=1, pull=1), row(lp=1, lp_primary=1, push=1),
        row(lp=1, lp_secondary=-1, pull=1), row(lp=1, lp_secondary=-1, push=1),
        row(hp=1, aux=1), row(point["lp_outer_relative_v"], lp=1), row(point["lp_inner_relative_v"], lp=1),
        row(point["entrance_lens_v"]), row(point["end_lens_relative_v"], lp=1),
        row(lp=1, shield=1), row(hp=1),
    )
    return DriveTable({(instance, name): d for name, d in inputs.items()},
                      {(instance, f"E{i:02}"): r for i, r in enumerate(groups, 1)}), pulse_s
