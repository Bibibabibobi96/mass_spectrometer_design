"""Fixed IP electrode connections and the resolved extraction sequence, in SI."""

from dataclasses import dataclass, fields, replace

from ...fields.drive import PulseDrive, RFDrive, Ramp, StaticDrive
from ...fields.timing import Timing
from ...fields.wiring import Connection, PhaseLock, Wiring
from ...physics.quantities import real64


def extraction_wiring(instance):
    """E01 through E15. A common oscillator does not imply a common gate or amplitude."""
    def row(**gains):
        return Connection(0., {(instance, k): gain for k, gain in gains.items()})

    groups = (
        row(guide_dc=1, guide=1), row(guide_dc=1, guide=-1),
        row(hp=1, hp_rf=1), row(hp=1, hp_rf=-1),
        row(lp=1, lp_primary=1, pull=1), row(lp=1, lp_primary=1, push=1),
        row(lp=1, lp_secondary=-1, pull=1), row(lp=1, lp_secondary=-1, push=1),
        row(hp=1, aux=1), row(outer=1, lp=1), row(inner=1, lp=1),
        row(entrance=1), row(end=1, lp=1), row(lp=1, shield=1), row(hp=1),
    )
    locks = tuple(PhaseLock((instance, "lp_primary"), (instance, name))
                  for name in ("guide", "hp_rf", "lp_secondary"))
    return Wiring({(instance, f"E{i:02}"): r for i, r in enumerate(groups, 1)}, locks)


@dataclass(frozen=True, kw_only=True)
class Extraction:
    """Absolute times and single-pole peak amplitudes. Re-resolve the whole setting after a retune."""
    rf: RFDrive
    guide_peak_v: float
    delay_cycles: float
    capture_end_s: float
    transfer_end_s: float
    lift_end_s: float
    capture_hp_offset_v: float
    capture_lp_offset_v: float
    guide_offset_v: float
    hp_aux_capture_relative_v: float
    hp_aux_transfer_relative_v: float
    hp_transfer_offset_v: float
    lp_outer_relative_v: float
    lp_inner_relative_v: float
    entrance_lens_v: float
    end_lens_relative_v: float
    extraction_push_relative_v: float
    extraction_pull_relative_v: float
    extraction_shield_relative_v: float
    lift_v: float

    def __post_init__(self):
        if type(self.rf) is not RFDrive or self.rf.stop_s is not None:
            raise ValueError("Provide the continuous RF carrier before gate timing")
        for f in fields(self):
            if f.name != "rf":
                object.__setattr__(self, f.name, real64(getattr(self, f.name)))
        if not self.capture_end_s <= self.transfer_end_s < self.lift_end_s or self.delay_cycles < 0:
            raise ValueError("Invalid capture, transfer, lift or quench timing")

    def resolve(self, instance, *, quench_s):
        primary = replace(self.rf, stop_s=quench_s)
        timing = Timing(oscillator=(instance, "lp_primary"), cycles=self.delay_cycles)
        pulse = None if quench_s is None else timing.after(quench_s, {timing.oscillator: primary})

        def change(before, after):
            return PulseDrive(after-before, self.capture_end_s, None, before)

        def kick(value):
            return StaticDrive(0) if pulse is None else PulseDrive(value, pulse, None)

        inputs = {
            "guide": self.rf.with_amplitude_v(self.guide_peak_v),
            "hp_rf": self.rf, "lp_primary": primary, "lp_secondary": replace(self.rf, stop_s=pulse),
            "hp": change(self.capture_hp_offset_v, self.hp_transfer_offset_v),
            "aux": change(self.hp_aux_capture_relative_v, self.hp_aux_transfer_relative_v),
            "lp": Ramp(self.transfer_end_s, self.lift_end_s, self.capture_lp_offset_v, self.lift_v, "cubic"),
            "pull": kick(self.extraction_pull_relative_v), "push": kick(self.extraction_push_relative_v),
            "shield": kick(self.extraction_shield_relative_v),
            "guide_dc": StaticDrive(self.guide_offset_v), "outer": StaticDrive(self.lp_outer_relative_v),
            "inner": StaticDrive(self.lp_inner_relative_v), "entrance": StaticDrive(self.entrance_lens_v),
            "end": StaticDrive(self.end_lens_relative_v),
        }
        channels = {(instance, name): d for name, d in inputs.items()}
        return extraction_wiring(instance).bind(channels), pulse
