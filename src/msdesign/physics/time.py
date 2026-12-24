"""Experiment seconds and calibrated tick references, independent of device behavior."""

from bisect import bisect_right
from dataclasses import dataclass
from math import floor, isfinite, ulp

import numpy as np

from .quantities import Channel, array64, channel_key, immutable, integer, real64, real_fields, vector


def clock(time_s, *, events=False):
    t = array64(time_s)
    if t.ndim != 1 or (np.any(np.diff(t) < 0) if events else not t.size or np.any(np.diff(t) <= 0)):
        raise ValueError("Require ordered times, strictly increasing for samples")
    return immutable(t)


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
        t = self.epoch_s + np.arange(first, first+n, dtype=np.int64)*self.period_s
        if max(ulp(t[0]), ulp(t[-1])) > self.period_s:
            raise ValueError("Clock cannot resolve adjacent ticks, use a local tick origin")
        return clock(t)

    def tick_at(self, time_s):
        """Index of a half-open interval using the same represented edges as times()."""
        t, zero, dt = real64(time_s), self.epoch_s, self.period_s
        index = (t-zero)/dt
        if not isfinite(index) or abs(index) >= 2**53 or ulp(t) > dt:
            raise ValueError("Unresolved clock tick, use a local tick origin")
        n = floor(index)
        n += int(t >= zero+(n+1)*dt)-int(t < zero+n*dt)
        if not zero+n*dt <= t < zero+(n+1)*dt:
            raise ValueError("Time outside the resolved clock interval")
        return n


@dataclass(frozen=True)
class TickOrigin:
    """Zero of local seconds, retaining the clock calibration and exact hardware tick."""
    clock: SampleClock
    tick: int

    def __post_init__(self):
        if type(self.clock) is not SampleClock:
            raise ValueError("Specify the calibrated sampling clock")
        object.__setattr__(self, "tick", integer(self.tick))

    def relative_s(self, ticks):
        # Subtract as Python integers, including exclusive boundaries past INT64_MAX.
        delta = np.fromiter((integer(x)-self.tick for x in ticks), dtype=float, count=len(ticks))
        farthest = np.max(np.abs(delta), initial=0.)
        if farthest >= 2**53 or ulp(float(farthest)*self.clock.period_s) > self.clock.period_s:
            raise ValueError("Select a closer local tick origin before conversion to seconds")
        return immutable(array64(delta*self.clock.period_s))


@dataclass(frozen=True, eq=False)
class PulseTimes:
    """Effective starts on one channel and half-open intervals with known history."""
    channel: Channel
    time_s: np.ndarray
    coverage_s: tuple[tuple[float, float], ...]
    reference: TickOrigin | None = None

    def __post_init__(self):
        if self.reference is not None and type(self.reference) is not TickOrigin:
            raise ValueError("Specify the clock and tick for a local time axis")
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
    def from_slots(cls, channel, slots, *, clock, first=0, reference=None):
        """One measured slot per tick. 1 fired, 0 quiet including misses, -1 unknown."""
        code = array64(slots)
        if code.ndim != 1 or not np.isin(code, [-1, 0, 1]).all():
            raise ValueError("Require effective, quiet or unknown slots")
        if reference is None:
            edges = clock.times(first, len(code)+1)
        else:
            if type(reference) is not TickOrigin or reference.clock != clock:
                raise ValueError("Slot reference must use the same calibrated clock")
            first = integer(first)
            edges = reference.relative_s(range(first, first+len(code)+1))
        runs = np.flatnonzero(np.diff(code != -1, prepend=False, append=False)).reshape(-1, 2)
        return cls(channel, edges[:-1][code == 1], tuple(map(tuple, edges[runs])), reference)

    def require_reference(self, reference):
        if reference != self.reference:
            raise ValueError("Pulse and observation clocks require the same explicit reference")

    def covers(self, first_s, last_s, *, delays_s=(0., 0.), right_open=False, reference=None):
        """Is every possible start for this arrival window and delay range known?"""
        self.require_reference(reference)
        a, b = real64(first_s), real64(last_s)
        low, high = vector(delays_s, 2)
        if low > high:
            raise ValueError("Reversed delay limits")
        i = bisect_right(self.coverage_s, a, key=lambda span: span[0]+high)
        if i == 0:
            return False
        end = self.coverage_s[i-1][1]+low
        return a < b <= end if right_open else a <= b < end
