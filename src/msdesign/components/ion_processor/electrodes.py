"""Fixed IP electrode connections and the resolved extraction sequence, in SI."""

from dataclasses import dataclass, fields, replace

from ...fields.drive import PulseDrive, RFDrive, Ramp, SampledDrive, Segments, StaticDrive
from ...fields.timing import Timing
from ...fields.wiring import Connection, PhaseLock, Wiring
from ...physics.quantities import real64


def extraction_wiring(instance, *, hp_phase_rad=0.):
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
    locks = tuple(PhaseLock((instance, "lp_primary"), (instance, name), hp_phase_rad if name == "hp_rf" else 0.)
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
    hp_phase_rad: float = 0.
    pulse_delay_s: float = 0.

    def __post_init__(self):
        if type(self.rf) is not RFDrive or self.rf.stop_s is not None:
            raise ValueError("Provide the continuous RF carrier before gate timing")
        for f in fields(self):
            if f.name != "rf":
                object.__setattr__(self, f.name, real64(getattr(self, f.name)))
        if (not self.capture_end_s <= self.transfer_end_s < self.lift_end_s
                or min(self.delay_cycles, self.pulse_delay_s) < 0):
            raise ValueError("Invalid capture, transfer, lift or quench timing")

    def resolve(self, instance, *, quench_s, primary_tail=None, secondary_tail=None):
        """Tails replace the gated oscillator at the edge, never the common bias."""
        def gated(carrier, tail):
            if tail is None:
                return carrier
            if (type(tail) not in (Ramp, SampledDrive) or tail.breaks_s[0] != carrier.stop_s
                    or (type(tail) is SampledDrive and tail.periods != 1)):
                raise ValueError("Specify a single shutdown trace starting at its RF gate")
            return Segments((carrier.stop_s,), (carrier, tail))

        primary = replace(self.rf, stop_s=quench_s)
        timing = Timing(oscillator=(instance, "lp_primary"), cycles=self.delay_cycles)
        secondary_s = None if quench_s is None else timing.after(quench_s, {timing.oscillator: primary})
        pulse = None if secondary_s is None else Timing(delay_s=self.pulse_delay_s).after(secondary_s)

        def change(before, after):
            return PulseDrive(after-before, self.capture_end_s, None, before)

        def kick(value):
            return StaticDrive(0) if pulse is None else PulseDrive(value, pulse, None)

        inputs = {
            "guide": self.rf.with_amplitude_v(self.guide_peak_v),
            "hp_rf": replace(self.rf, phase_rad=self.rf.phase_rad+self.hp_phase_rad),
            "lp_primary": gated(primary, primary_tail),
            "lp_secondary": gated(replace(self.rf, stop_s=secondary_s), secondary_tail),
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
        return extraction_wiring(instance, hp_phase_rad=self.hp_phase_rad).bind(channels), pulse
