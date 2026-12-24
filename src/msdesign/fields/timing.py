"""Resolve timing relations against a named oscillator on the experiment clock."""

from dataclasses import dataclass
from math import pi, sqrt
from typing import Literal, get_args

from ..physics.quantities import Channel, channel_key, real64
from .drive import RFDrive, Segments, SumDrive, Sweep


def _phase_time(rf, t, target):
    # Compare clock values, not the modulo of a large rounded phase at a crossing.
    f = rf.frequency_hz
    shift = (target-rf.phase_rad)/(2*pi)
    if type(f) is Sweep:
        shift += f.cycles(rf.time_zero_s)
        nearest = round(f.cycles(t)-shift) + shift

        def instant(count):
            if count < 0:
                return f.start_s+count/f.start_hz
            return _after_cycles(f.start_s, f, count)
    else:
        nearest = round(f*(t-rf.time_zero_s)-shift) + shift

        def instant(count):
            return rf.time_zero_s + count/f

    candidate = instant(nearest)
    if candidate >= t:
        return candidate
    following = instant(nearest+1)
    if following <= t:
        raise ValueError("Clock cannot resolve target phase")
    return following


def _after_cycles(t, f, cycles):
    if type(f) is not Sweep:
        return t + cycles/f
    if t < f.start_s:
        first = (f.start_s-t)*f.start_hz
        if cycles <= first:
            return t + cycles/f.start_hz
        cycles -= first
        t = f.start_s
    if t < f.stop_s:
        hz = f.start_hz + f.rate*(t-f.start_s)
        ramp = .5*(hz+f.stop_hz)*(f.stop_s-t)
        if cycles < ramp:
            # Positive root of n = f dt + rate dt²/2, stable for small rates.
            return t + 2*cycles/(hz+sqrt(max(0., hz*hz+2*f.rate*cycles)))
        cycles -= ramp
        t = f.stop_s
    return t + cycles/f.stop_hz


@dataclass(frozen=True)
class Timing:
    """One relation. A phase target is inclusive and refers to the oscillator, even if gated."""

    delay_s: float | None = None
    oscillator: Channel | None = None
    cycles: float | None = None
    phase_rad: float | None = None

    def __post_init__(self):
        if sum(x is not None for x in (self.delay_s, self.cycles, self.phase_rad)) != 1:
            raise ValueError("Specify exactly one of seconds, cycles or target phase")
        if self.delay_s is None:
            channel_key(self.oscillator)
        elif self.oscillator is not None:
            raise ValueError("Fixed seconds cannot reference oscillator")
        for key in ("delay_s", "cycles", "phase_rad"):
            if getattr(self, key) is not None:
                value = real64(getattr(self, key))
                if key != "phase_rad" and value < 0:
                    raise ValueError("Delay must be nonnegative")
                object.__setattr__(self, key, value)

    def after(self, time_s, channels=None):
        t = real64(time_s)
        if self.delay_s is not None:
            delay = self.delay_s
            result = t + delay
        else:
            rf = None if channels is None else channels.get(self.oscillator)
            if type(rf) is SumDrive:
                carriers = [term for term in rf.terms if type(term) is RFDrive]
                rf = carriers[0] if len(carriers) == 1 else None
            if type(rf) is not RFDrive:
                raise ValueError("Relative timing requires a known RF channel with unique carrier")
            if self.phase_rad is not None:
                return real64(_phase_time(rf, t, self.phase_rad))
            delay = self.cycles
            result = _after_cycles(t, rf.frequency_hz, delay)
        if delay and result <= t:
            raise ValueError("Clock cannot resolve control time")
        return real64(result)


TriggerKind = Literal["causal", "retrospective"]


@dataclass(frozen=True)
class Trigger:
    """The selected event and when the evidence for that choice is available."""

    kind: TriggerKind
    observed_s: float
    available_s: float

    def __post_init__(self):
        object.__setattr__(self, "observed_s", real64(self.observed_s))
        object.__setattr__(self, "available_s", real64(self.available_s))
        if self.kind not in get_args(TriggerKind) or self.observed_s > self.available_s:
            raise ValueError("Specify trigger type and availability at or after observation")


@dataclass(frozen=True)
class Action:
    """One named change. effective_s is its first possible physical influence."""

    channel: Channel
    command_s: float
    effective_s: float

    def __post_init__(self):
        channel_key(self.channel)
        object.__setattr__(self, "command_s", real64(self.command_s))
        object.__setattr__(self, "effective_s", real64(self.effective_s))


@dataclass(frozen=True)
class Control:
    trigger: Trigger
    actions: tuple[Action, ...]

    def __post_init__(self):
        actions = tuple(self.actions)
        if type(self.trigger) is not Trigger or not actions or any(type(a) is not Action for a in actions):
            raise ValueError("Specify control basis and action")
        if len({(a.channel, a.effective_s) for a in actions}) != len(actions):
            raise ValueError("Conflicting simultaneous channel controls")
        if self.trigger.kind == "causal" and any(
                not self.trigger.available_s <= a.command_s <= a.effective_s for a in actions):
            raise ValueError("Causal control cannot precede information or command")
        object.__setattr__(self, "actions", tuple(sorted(actions, key=lambda a: (a.effective_s, a.channel))))

    @property
    def first_effect_s(self):
        return self.actions[0].effective_s


def switched(table, controls, *, waveforms):
    """Resolve all committed edges on the experiment clock. No trigger or timing inside a drive."""
    edges = {}
    for control in controls:
        for action in control.actions:
            key = action.channel, action.effective_s
            if key in edges or action.channel not in table.channels:
                raise ValueError("Duplicate switch or missing independent channel")
            edges[key] = action
    if edges.keys() != waveforms.keys():
        raise ValueError("Each effective edge requires a unique new waveform")
    updates = {}
    for channel, drive in table.channels.items():
        times = tuple(sorted(t for k, t in edges if k == channel))
        if times:
            updates[channel] = Segments(times, (drive, *(waveforms[channel, t] for t in times)))
    return table.updated(updates) if updates else table
