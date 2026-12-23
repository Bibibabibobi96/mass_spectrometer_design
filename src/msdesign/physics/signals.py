"""Measured quantities in experiment time. No equipment behavior or file access."""

from bisect import bisect_right
from dataclasses import dataclass, replace

import numpy as np

from .quantities import Channel, array64, channel_key, immutable, integer, integers64, real64, real_fields, vector
from .response import ResponseScope, check_chain

_SCOPES = ("hardware", "selected", "expectation", "diagnostic")


def clock(time_s, *, events=False):
    t = array64(time_s)
    if t.ndim != 1 or (np.any(np.diff(t) < 0) if events else not t.size or np.any(np.diff(t) <= 0)):
        raise ValueError("Require ordered times, strictly increasing for samples")
    return immutable(t)


def _column(values, times):
    y = array64(values, allow_missing=True)
    if y.shape != times.shape:
        raise ValueError("Provide one value per observation")
    return immutable(y)


@dataclass(frozen=True, eq=False)
class PulseTimes:
    """Effective starts on one channel and half-open intervals with known history."""
    channel: Channel
    time_s: np.ndarray
    coverage_s: tuple[tuple[float, float], ...]

    def __post_init__(self):
        channel_key(self.channel)
        t = clock(self.time_s, events=True)
        spans = []
        for a, b in self.coverage_s:
            a, b = real64(a), real64(b)
            if a >= b or spans and a < spans[-1][1]:
                raise ValueError("Expected ordered disjoint coverage")
            if spans and a == spans[-1][1]:
                a = spans.pop()[0]
            spans.append((a, b))
        if (np.any(np.diff(t) == 0) or
                sum(t.searchsorted(b)-t.searchsorted(a) for a, b in spans) != len(t)):
            raise ValueError("Supply distinct effective starts inside known history")
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "coverage_s", tuple(spans))

    @classmethod
    def from_slots(cls, channel, slots, *, clock, first=0):
        """One measured slot per tick. 1 fired, 0 quiet including misses, -1 unknown."""
        code = array64(slots)
        if code.ndim != 1 or not np.isin(code, [-1, 0, 1]).all():
            raise ValueError("Require effective, quiet or unknown slots")
        edges = clock.times(first, len(code)+1)
        runs = np.flatnonzero(np.diff(code != -1, prepend=False, append=False)).reshape(-1, 2)
        return cls(channel, edges[:-1][code == 1], tuple(map(tuple, edges[runs])))

    def covers(self, first_s, last_s, *, delays_s=(0., 0.), right_open=False):
        """Is every possible start for this arrival window and delay range known?"""
        a, b = real64(first_s), real64(last_s)
        low, high = vector(delays_s, 2)
        if low > high:
            raise ValueError("Reversed delay limits")
        i = bisect_right(self.coverage_s, a, key=lambda span: span[0]+high)
        if i == 0:
            return False
        end = self.coverage_s[i-1][1]+low
        return a < b <= end if right_open else a <= b < end


@dataclass(frozen=True, eq=False)
class Events:
    """One occurrence per row. Charge outputs and logic edges are distinct inputs."""
    channel: Channel
    time_s: np.ndarray
    charge_c: np.ndarray | None = None
    scope: str = "hardware"
    response: tuple[ResponseScope, ...] = ()

    def __post_init__(self):
        channel_key(self.channel)
        object.__setattr__(self, "time_s", clock(self.time_s, events=True))
        if self.scope not in ("hardware", "selected"):
            raise ValueError("Declare physical inputs or restricted contributions")
        if self.charge_c is not None:
            object.__setattr__(self, "charge_c", _column(array64(self.charge_c), self.time_s))
        object.__setattr__(self, "response", tuple(self.response))
        check_chain(*self.response)


@dataclass(frozen=True, eq=False)
class Waveform:
    """Point values or aperture averages centered on the given clock. NaN denotes a gap."""
    channel: Channel
    time_s: np.ndarray
    values: np.ndarray
    unit: str
    aperture_s: float = 0.
    scope: str = "hardware"
    paths: tuple[tuple[ResponseScope, ...], ...] = ()

    def __post_init__(self):
        channel_key(self.channel)
        object.__setattr__(self, "time_s", clock(self.time_s))
        object.__setattr__(self, "values", _column(self.values, self.time_s))
        real_fields(self, "aperture_s")
        if self.unit not in ("V", "A", "C", "code") or self.aperture_s < 0 or self.scope not in _SCOPES:
            raise ValueError("Specify voltage, current, charge or raw codes, aperture and coverage")
        if self.unit == "code" and (np.any(np.abs(self.values) >= 2**53)
                                    or np.any(self.values != np.trunc(self.values), where=~np.isnan(self.values))):
            raise ValueError("Raw codes must be exactly representable integers or missing")
        paths = tuple(tuple(path) for path in self.paths)
        for path in paths:
            check_chain(*path)
        object.__setattr__(self, "paths", paths)

    def through(self, stage):
        """Extend each contributing calibrated path, including paths before a junction."""
        if stage is None:
            if self.paths:
                raise ValueError("Identify the added process after a calibrated response")
            return ()
        return tuple((*path, stage) for path in self.paths or ((),))


@dataclass(frozen=True, eq=False)
class Intervals:
    """Ordered disjoint exposure windows. Gaps between windows carry no reading."""
    channel: Channel
    start_s: np.ndarray
    stop_s: np.ndarray
    values: np.ndarray
    unit: str
    scope: str = "hardware"

    def __post_init__(self):
        channel_key(self.channel)
        a, b = clock(self.start_s, events=True), clock(self.stop_s, events=True)
        if (a.shape != b.shape or np.any(a >= b) or np.any(a[1:] < b[:-1])
                or self.unit not in ("C", "A", "count", "V") or self.scope not in _SCOPES):
            raise ValueError("Specify disjoint positive intervals, quantity and scope")
        object.__setattr__(self, "start_s", a)
        object.__setattr__(self, "stop_s", b)
        values = integers64(self.values) if self.unit == "count" else _column(self.values, a)
        if self.unit == "count" and (values.shape != a.shape or np.any(values < 0)):
            raise ValueError("Require one nonnegative integer count per exposure")
        object.__setattr__(self, "values", values)

    def mean_current(self):
        if self.unit != "C":
            raise ValueError("Expected charge per exposure")
        return replace(self, values=self.values/(self.stop_s-self.start_s), unit="A")


@dataclass(frozen=True)
class SampleClock:
    """Tick zero in experiment seconds. Subtract integer ticks before conversion for fine timing."""
    epoch_s: float
    period_s: float

    def __post_init__(self):
        real_fields(self, "epoch_s", "period_s")
        if self.period_s <= 0:
            raise ValueError("Positive sample period required")

    def times(self, first, count):
        first, n = integer(first), integer(count)
        if n <= 0 or max(abs(first), abs(first+n-1)) >= 2**53:
            raise ValueError("Provide a positive count and exactly representable clock indices")
        return clock(self.epoch_s + np.arange(first, first+n, dtype=np.int64)*self.period_s)


@dataclass(frozen=True, eq=False)
class Sensitivity:
    """Static dimensionless potential and/or inverse-metre vector, never a force source."""
    terminal: Channel
    problem: str
    positions_m: np.ndarray
    psi: np.ndarray | None = None
    per_m: np.ndarray | None = None

    def __post_init__(self):
        channel_key(self.terminal)
        points = array64(self.positions_m)
        if (not self.problem.strip() or points.ndim != 2 or points.shape[1] != 3
                or self.psi is None and self.per_m is None):
            raise ValueError("Identify the auxiliary problem and sampled quantities")
        object.__setattr__(self, "positions_m", immutable(points))
        if self.psi is not None:
            object.__setattr__(self, "psi", _column(self.psi, points[:, 0]))
        if self.per_m is not None:
            x = array64(self.per_m, allow_missing=True)
            if x.shape != points.shape or np.any(np.isnan(x).any(axis=1) != np.isnan(x).all(axis=1)):
                raise ValueError("A missing vector requires three missing components")
            object.__setattr__(self, "per_m", immutable(x))


@dataclass(frozen=True, eq=False)
class Impulse:
    """Piecewise linear response per input coulomb, zero outside declared support."""
    lag_s: np.ndarray
    values: np.ndarray
    unit: str
    scope: ResponseScope

    def __post_init__(self):
        lag = clock(self.lag_s)
        if lag.size < 2 or lag[0] < 0 or self.unit not in ("1/s", "V/C") or type(self.scope) is not ResponseScope:
            raise ValueError("Specify a causal calibrated current or voltage impulse with provenance")
        object.__setattr__(self, "lag_s", lag)
        object.__setattr__(self, "values", _column(array64(self.values), lag))

    @classmethod
    def normalized(cls, lag_s, shape, *, mode, scale, unit, scope):
        """Scale multiplies a unit absolute peak or a unit signed area."""
        pulse = cls(lag_s, shape, unit, scope)
        y = pulse.values
        if mode == "peak":
            norm = np.max(abs(y))
        elif mode == "area":
            cells = np.diff(pulse.lag_s)*(y[1:]+y[:-1])*.5
            norm = cells.sum()
            if abs(norm) <= 8*np.finfo(float).eps*np.sum(abs(cells)):
                raise ValueError("A bipolar pulse with vanishing area needs peak or absolute calibration")
        else:
            raise ValueError("Choose peak or area normalization")
        if not norm:
            raise ValueError("Zero response cannot be normalized")
        return cls(lag_s, y*(real64(scale)/norm), unit, scope)


@dataclass(frozen=True)
class ReadoutGroup:
    """One installed resource with a fixed, complete set of inputs."""
    name: Channel
    inputs: tuple[Channel, ...]

    def __post_init__(self):
        channel_key(self.name)
        keys = tuple(map(channel_key, self.inputs))
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("List each physical input once, including quiet channels")
        object.__setattr__(self, "inputs", keys)

    def ordered(self, signals):
        items = tuple(signals)
        by_name = {item.channel: item for item in items}
        if len(items) != len(by_name) or by_name.keys() != set(self.inputs):
            raise ValueError("Missing, duplicate or foreign physical input")
        return tuple(by_name[k] for k in self.inputs)


@dataclass(frozen=True)
class Discriminator:
    threshold_v: float
    reset_v: float
    polarity: int = 1
    interpolate: bool = True

    def __post_init__(self):
        real_fields(self, "threshold_v", "reset_v")
        object.__setattr__(self, "polarity", integer(self.polarity))
        if (self.polarity not in (-1, 1) or type(self.interpolate) is not bool
                or self.polarity*(self.threshold_v-self.reset_v) <= 0):
            raise ValueError("Order trigger and reset levels in the chosen direction")


@dataclass(frozen=True)
class Timer:
    clock: SampleClock
    dead_s: float
    extending: bool
    capacity: int | None = None

    def __post_init__(self):
        real_fields(self, "dead_s")
        if self.capacity is not None:
            object.__setattr__(self, "capacity", integer(self.capacity))
        if (type(self.clock) is not SampleClock or self.dead_s < 0 or type(self.extending) is not bool
                or self.capacity is not None and self.capacity < 1):
            raise ValueError("Specify time bins, recovery law and optional positive record limit")


@dataclass(frozen=True)
class Digitizer:
    clock: SampleClock
    aperture_s: float
    lower_v: float
    upper_v: float
    bits: int

    def __post_init__(self):
        real_fields(self, "aperture_s", "lower_v", "upper_v")
        object.__setattr__(self, "bits", integer(self.bits))
        if (type(self.clock) is not SampleClock or self.aperture_s < 0
                or self.upper_v <= self.lower_v or not 1 <= self.bits <= 32):
            raise ValueError("Provide clock, aperture and finite ADC range with 1 to 32 bits")
