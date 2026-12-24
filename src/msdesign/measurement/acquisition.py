"""Recorded channels, time codes and hardware settings. No electronics simulation."""

from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Literal, get_args

import numpy as np

from ..physics.quantities import Channel, channel_key, integer, integers64, real_fields
from ..physics.time import PulseTimes, SampleClock, TickOrigin


@dataclass(frozen=True)
class Origin:
    """Unique input within a run or external file, including the recorded channel if present."""
    source: str
    record: str
    channel: Channel | None = None

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in (self.source, self.record)):
            raise ValueError("Specify acquisition and record identities")
        if self.channel is not None:
            channel_key(self.channel)


@dataclass(frozen=True, eq=False)
class TimeCodes:
    """One recorded channel in a known half-open acquisition. No rejected slots or recovery state."""
    origin: Origin
    clock: SampleClock
    ticks: np.ndarray
    start: int
    stop: int
    overflow: bool = False

    def __post_init__(self):
        t = integers64(self.ticks)
        start, stop = integer(self.start), integer(self.stop)
        if (not isinstance(self.origin, Origin) or self.origin.channel is None
                or type(self.overflow) is not bool or type(self.clock) is not SampleClock
                or start >= stop or np.any(t[1:] < t[:-1])
                or (t.size and (int(t[0]) < start or int(t[-1]) >= stop))):
            raise ValueError("Require ordered records inside the stated acquisition")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "stop", stop)
        object.__setattr__(self, "ticks", t)

    def relative_s(self, origin_tick):
        return TickOrigin(self.clock, origin_tick).relative_s(self.ticks)

    def pulse_times(self, origin_tick):
        """For a recorded drive monitor only. Keep trigger quantization in the error budget."""
        if self.overflow:
            raise ValueError("Incomplete trigger history")
        zero = TickOrigin(self.clock, origin_tick)
        span = zero.relative_s((self.start, self.stop))
        return PulseTimes(self.origin.channel, zero.relative_s(self.ticks), (span,), zero)

    def edge_indices(self, edges):
        """First row at or after each edge. Exclusive limits can exceed signed int64."""
        e = tuple(map(integer, edges))
        if (len(e) < 2 or e[0] < self.start or e[-1] > self.stop or
                any(a >= b for a, b in zip(e, e[1:]))):
            raise ValueError("Require increasing edges inside the acquisition")
        if -(1 << 63) <= e[0] and e[-1] < 1 << 63:
            return np.searchsorted(self.ticks, e)
        return np.fromiter((bisect_left(self.ticks, k, key=int) for k in e), dtype=np.intp)

    def window(self, start, stop):
        """Return a view of an observed interval, preserving the original row offset."""
        i, j = self.edge_indices((start, stop))
        return int(i), replace(self, ticks=self.ticks[i:j], start=start, stop=stop)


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

    def ordered(self, signals, kind):
        items = tuple(signals)
        if any(type(item) is not kind for item in items):
            raise ValueError("Supply one signal of the required kind per input")
        by_name = {item.channel: item for item in items}
        if len(items) != len(by_name) or by_name.keys() != set(self.inputs):
            raise ValueError("Missing, duplicate or foreign physical input")
        return tuple(by_name[k] for k in self.inputs)


Polarity = Literal[-1, 1]


@dataclass(frozen=True)
class Discriminator:
    threshold_v: float
    reset_v: float
    polarity: Polarity = 1
    interpolate: bool = True

    def __post_init__(self):
        real_fields(self, "threshold_v", "reset_v")
        object.__setattr__(self, "polarity", integer(self.polarity))
        if (type(self.polarity) is not int or self.polarity not in get_args(Polarity) or type(self.interpolate) is not bool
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
