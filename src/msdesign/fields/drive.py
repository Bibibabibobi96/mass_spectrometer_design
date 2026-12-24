"""Voltages on the absolute experiment clock. All intervals switch on their left edge."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from math import pi
from typing import Literal, get_args

import numpy as np

from ..physics.quantities import array64, immutable, integer, real64, real_fields as _values
from ..physics.time import PulseTimes


RampShape = Literal["linear", "cubic"]
Carrier = Literal["sine", "cosine"]
Interpolation = Literal["linear", "hold"]
Outside = Literal["reject", "hold", "zero"]


def _time(value):
    if np.isscalar(value):
        return real64(value)
    t = array64(value)
    return float(t) if t.ndim == 0 else t


def breaks_s(drives):
    """Absolute times to split steps. Coincident edges have one right-hand state."""
    return tuple(sorted({t for drive in drives for t in drive.breaks_s}))


@dataclass(frozen=True)
class StaticDrive:
    amplitude_v: float
    breaks_s = ()

    def __post_init__(self):
        _values(self, "amplitude_v")

    def voltage_v(self, time_s):
        if np.isscalar(time_s):
            real64(time_s)
            return self.amplitude_v
        return np.full_like(array64(time_s), self.amplitude_v)[()]


@dataclass(frozen=True)
class PulseDrive:
    """Add amplitude on [start, stop). An explicit None stop denotes a lasting step."""

    amplitude_v: float
    start_s: float
    stop_s: float | None
    bias_v: float = 0.0
    period_s: float | None = None
    count: int = 1

    def __post_init__(self):
        _values(self, "amplitude_v", "start_s", "bias_v")
        real64(self.bias_v + self.amplitude_v)
        object.__setattr__(self, "count", integer(self.count))
        if self.stop_s is not None:
            _values(self, "stop_s")
            if self.start_s >= self.stop_s:
                raise ValueError("Pulse start must precede end")
        if self.count == 1 and self.period_s is None:
            return
        _values(self, "period_s")
        if self.count < 2 or self.stop_s is None or self.period_s <= self.stop_s-self.start_s:
            raise ValueError("Specify pulse count and period exceeding width")
        if any(b <= a for a, b in zip(self.breaks_s, self.breaks_s[1:])):
            raise ValueError("Experiment clock cannot resolve pulse train edges")

    @cached_property
    def breaks_s(self):
        if self.period_s is None:
            return (self.start_s,) if self.stop_s is None else (self.start_s, self.stop_s)
        return tuple(real64(t + n*self.period_s) for n in range(self.count)
                     for t in (self.start_s, self.stop_s))

    def voltage_v(self, time_s):
        t = _time(time_s)
        if self.period_s is not None:
            on = np.searchsorted(self._edges, t, side="right") % 2
        else:
            on = t >= self.start_s
            if self.stop_s is not None:
                on = on & (t < self.stop_s)
        return self.bias_v + self.amplitude_v*on

    @cached_property
    def _edges(self):
        return immutable(np.asarray(self.breaks_s))


@dataclass(frozen=True)
class Ramp:
    start_s: float
    stop_s: float
    start_v: float
    stop_v: float
    shape: RampShape

    def __post_init__(self):
        _values(self, "start_s", "stop_s", "start_v", "stop_v")
        if self.start_s >= self.stop_s or type(self.shape) is not str or self.shape not in get_args(RampShape):
            raise ValueError("Specify increasing transition interval and linear or cubic shape")

    @property
    def breaks_s(self):
        return self.start_s, self.stop_s

    def voltage_v(self, time_s):
        u = (_time(time_s)-self.start_s)/(self.stop_s-self.start_s)
        u = min(1., max(0., u)) if type(u) is float else np.clip(u, 0., 1.)
        s = u if self.shape == "linear" else u*u*(3-2*u)
        return (1-s)*self.start_v + s*self.stop_v


@dataclass(frozen=True, eq=False)
class SampledDrive:
    """Offsets from an explicit origin. scale_v=None means samples already in volts."""

    time_s: np.ndarray
    samples: np.ndarray = field(metadata={"unit": lambda x: "V" if x.scale_v is None else "1"})
    time_zero_s: float
    reference_v: float
    scale_v: float | None
    interpolation: Interpolation
    outside: Outside
    periods: int

    def __post_init__(self):
        _values(self, "time_zero_s", "reference_v")
        t, y = immutable(array64(self.time_s)), immutable(array64(self.samples))
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "samples", y)
        object.__setattr__(self, "periods", integer(self.periods))
        if self.scale_v is not None:
            _values(self, "scale_v")
        if t.ndim != 1 or t.size < 2 or t.shape != y.shape or self.periods < 1:
            raise ValueError("Specify paired times and voltages and positive integer cycle count")
        if (type(self.interpolation) is not str or self.interpolation not in get_args(Interpolation)
                or type(self.outside) is not str or self.outside not in get_args(Outside)):
            raise ValueError("Specify interpolation and out-of-range policy")
        if not np.all(np.diff(self._knots) > 0) or not np.isfinite(self._knots).all():
            raise ValueError("Experiment sample times must increase strictly")
        if not np.isfinite(self._volts).all():
            raise ValueError("Measured voltage conversion overflow")

    @cached_property
    def _volts(self):
        if self.reference_v == 0 and self.scale_v is None:
            return self.samples
        return immutable(self.reference_v + (self.samples if self.scale_v is None else self.scale_v*self.samples))

    @cached_property
    def _knots(self):
        t = self.time_s
        offsets = np.arange(self.periods)*(t[-1]-t[0])
        return immutable(self.time_zero_s + np.r_[(offsets[:, None]+t[:-1]).ravel(), offsets[-1]+t[-1]])

    @cached_property
    def breaks_s(self):
        return tuple(map(float, self._knots))

    def voltage_v(self, time_s):
        t, x, y = array64(time_s), self._knots, self._volts
        out = (t < x[0]) | (t > x[-1])
        if self.outside == "reject" and np.any(out):
            raise ValueError("Query outside measured voltage interval")
        i = np.clip(np.searchsorted(x, t, side="right")-1, 0, len(x)-2)
        j = i % (len(y)-1)
        v = y[j]
        if self.interpolation == "linear":
            w = (np.clip(t, x[0], x[-1])-x[i])/(x[i+1]-x[i])
            v = (1-w)*v + w*y[j+1]
        v = np.where(t >= x[-1], y[-1], v)
        return np.where(out, 0., v)[()] if self.outside == "zero" else v[()]


def gated_drive(pulses: PulseTimes, *, width_s, on_v, off_v, reference=None):
    """Rectangular gates from known starts. Initially closed, overlapping gates stay open."""
    pulses.require_reference(reference)
    width, on, off = real64(width_s), real64(on_v), real64(off_v)
    if len(pulses.coverage_s) != 1 or width <= 0:
        raise ValueError("Require one continuous known sequence and positive gate width")
    (a, b), = pulses.coverage_s
    starts = pulses.time_s
    ends = starts+width
    if np.any(ends <= starts) or not np.isfinite(ends).all():
        raise ValueError("Gate width not resolvable on experiment clock")
    t = np.unique(np.r_[a, starts, ends[ends < b], b])
    active = starts.searchsorted(t, "right") > ends.searchsorted(t, "right")
    return SampledDrive(t, np.where(active, on, off), 0., 0., None, "hold", "reject", 1)


@dataclass(frozen=True)
class Sweep:
    """Linear frequency ramp in Hz, constant on each side."""

    start_s: float
    stop_s: float
    start_hz: float
    stop_hz: float

    def __post_init__(self):
        _values(self, "start_s", "stop_s", "start_hz", "stop_hz")
        if self.start_s >= self.stop_s or min(self.start_hz, self.stop_hz) <= 0:
            raise ValueError("Sweep requires positive frequencies and increasing interval")

    @property
    def breaks_s(self):
        return self.start_s, self.stop_s

    @property
    def rate(self):
        return (self.stop_hz-self.start_hz)/(self.stop_s-self.start_s)

    def cycles(self, t):
        dt = t-self.start_s
        ramp = np.clip(dt, 0., self.stop_s-self.start_s)
        return (self.start_hz*np.minimum(dt, 0.) + (self.start_hz+.5*self.rate*ramp)*ramp
                + self.stop_hz*np.maximum(t-self.stop_s, 0.))


@dataclass(frozen=True)
class RFDrive:
    """Single-pole zero-to-peak carrier. stop_s gates output only."""

    amplitude_v: float | Ramp | SampledDrive
    frequency_hz: float | Sweep
    phase_rad: float = 0.0
    time_zero_s: float = 0.0
    waveform: Carrier = "sine"
    polarity: int = 1
    stop_s: float | None = None

    def __post_init__(self):
        _values(self, "phase_rad", "time_zero_s")
        object.__setattr__(self, "polarity", integer(self.polarity))
        if self.stop_s is not None:
            _values(self, "stop_s")
        if type(self.frequency_hz) is not Sweep:
            _values(self, "frequency_hz")
            if self.frequency_hz <= 0:
                raise ValueError("RF frequency must be positive")
        a = self.amplitude_v
        if type(a) is Ramp:
            low = min(a.start_v, a.stop_v)
        elif type(a) is SampledDrive:
            low = np.min(a._volts)
        else:
            _values(self, "amplitude_v")
            low = self.amplitude_v
        if low < 0 or self.polarity not in (-1, 1):
            raise ValueError("RF amplitude must be nonnegative with polarity ±1")
        if type(self.waveform) is not str or self.waveform not in get_args(Carrier):
            raise ValueError("RF waveform must be sine or cosine")

    @classmethod
    def from_peak_to_peak(cls, value_v, frequency_hz, *, measurement, **settings):
        if measurement not in ("single", "opposed_pair"):
            raise ValueError("Specify single or symmetric opposite-polarity peak-to-peak voltage")
        return cls(real64(value_v)/(2 if measurement == "single" else 4), frequency_hz, **settings)

    @property
    def period_s(self):
        if type(self.frequency_hz) is Sweep:
            raise ValueError("Sweep has no fixed period")
        return 1.0 / self.frequency_hz

    @property
    def breaks_s(self):
        edges = breaks_s(d for d in (self.amplitude_v, self.frequency_hz) if type(d) is not float)
        return edges if self.stop_s is None else (*[x for x in edges if x < self.stop_s], self.stop_s)

    def phase_at(self, time_s):
        return self._phase(_time(time_s))

    def _phase(self, t):
        f = self.frequency_hz
        cycles = (f.cycles(t)-f.cycles(self.time_zero_s) if type(f) is Sweep
                  else f*(t-self.time_zero_s))
        return 2*pi*cycles + self.phase_rad

    def retuned(self, at_s, frequency_hz, *, phase, phase_rad=None):
        at_s = real64(at_s)
        if phase == "reference" and phase_rad is None:
            return replace(self, frequency_hz=frequency_hz, stop_s=None)
        if phase == "continuous" and phase_rad is None:
            phase_rad = self.phase_at(at_s)
        elif phase != "reset" or phase_rad is None:
            raise ValueError("Choose continuous, reference or explicit reset phase")
        return replace(self, frequency_hz=frequency_hz, time_zero_s=at_s, phase_rad=phase_rad, stop_s=None)

    def voltage_v(self, time_s):
        t, a = _time(time_s), self.amplitude_v
        if self.stop_s is not None and type(t) is float and t >= self.stop_s:
            return 0.
        wave = np.sin if self.waveform == "sine" else np.cos
        mask = None if self.stop_s is None or type(t) is float else t < self.stop_s
        active = t if mask is None else t[mask]
        amplitude = a if type(a) is float else a.voltage_v(active)
        values = self.polarity*amplitude*wave(self._phase(active))
        if mask is None:
            return values
        v = np.zeros_like(t)
        v[mask] = values
        return v

    def with_amplitude_v(self, amplitude_v):
        return replace(self, amplitude_v=amplitude_v)


Elementary = StaticDrive | RFDrive | PulseDrive | Ramp | SampledDrive


@dataclass(frozen=True)
class SumDrive:
    """A flat sum, for example DC bias, quenchable RF and a delayed extraction pulse."""

    terms: tuple[Elementary, ...]

    def __post_init__(self):
        terms = tuple(self.terms)
        if not terms or any(type(d) not in get_args(Elementary) for d in terms):
            raise ValueError("Sum requires one nonempty layer of elementary waveforms")
        object.__setattr__(self, "terms", terms)

    @property
    def breaks_s(self):
        return breaks_s(self.terms)

    def voltage_v(self, time_s):
        return sum(d.voltage_v(time_s) for d in self.terms)


@dataclass(frozen=True)
class Segments:
    """One more piece than edges. Inactive pieces need not cover query times."""

    switches_s: tuple[float, ...]
    pieces: tuple[Elementary | SumDrive, ...]

    def __post_init__(self):
        edges = tuple(map(real64, self.switches_s))
        pieces = tuple(self.pieces)
        if not edges or len(pieces) != len(edges)+1 or tuple(sorted(set(edges))) != edges:
            raise ValueError("Specify waveforms at increasing switch times")
        if any(type(p) not in get_args(Elementary | SumDrive) for p in pieces):
            raise ValueError("Recursive segments forbidden")
        object.__setattr__(self, "switches_s", edges)
        object.__setattr__(self, "pieces", pieces)

    @cached_property
    def breaks_s(self):
        edges = set(self.switches_s)
        limits = (-np.inf, *self.switches_s, np.inf)
        for i, p in enumerate(self.pieces):
            edges.update(t for t in p.breaks_s if limits[i] < t < limits[i+1])
        return tuple(sorted(edges))

    def voltage_v(self, time_s):
        t = array64(time_s)
        index = np.searchsorted(self.switches_s, t, side="right")
        if t.ndim == 0:
            return self.pieces[index].voltage_v(t)
        result = np.empty_like(t)
        for i in np.unique(index):
            mask = index == i
            result[mask] = self.pieces[i].voltage_v(t[mask])
        return result


Drive = Elementary | SumDrive | Segments


def invariant_shift(drives, shift_s):
    """Certify only static voltages and whole cycles of every continuous carrier."""
    dt = real64(shift_s)
    for drive in drives:
        for d in drive.terms if isinstance(drive, SumDrive) else (drive,):
            if isinstance(d, StaticDrive):
                continue
            if (not isinstance(d, RFDrive) or d.stop_s is not None or type(d.amplitude_v) is not float
                    or type(d.frequency_hz) is not float or abs(dt*d.frequency_hz) >= 2**52
                    or round(dt*d.frequency_hz)/d.frequency_hz != dt):
                return False
    return True

