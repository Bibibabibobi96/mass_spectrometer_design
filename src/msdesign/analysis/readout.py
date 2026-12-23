"""Hardware-time discrimination, counting, digitization and gated integration."""

from itertools import groupby
from typing import NamedTuple

import numpy as np

from ..physics.quantities import Channel, gap_exceeded, immutable, integer, real64, vector
from ..physics.signals import Digitizer, Discriminator, Events, Intervals, ReadoutGroup, Timer, Waveform, clock
from ..physics.spectra import TimeCodes, relative_s
from .signals import exposure_mean, sample


def _hardware(wave, unit):
    if wave.scope != "hardware" or wave.unit != unit or wave.aperture_s:
        raise ValueError("Require complete hardware inputs at the correct instantaneous measurement stage")


class Latch(NamedTuple):
    channel: Channel
    paths: tuple
    setting: Discriminator
    last_s: float
    last_v: float
    raised_s: float | None


def discriminate(wave, setting, *, max_gap_s, state):
    """State None starts unarmed until a reset is observed. Carry an open edge across blocks."""
    _hardware(wave, "V")
    t, y = wave.time_s, wave.values*setting.polarity
    high, low = setting.polarity*setting.threshold_v, setting.polarity*setting.reset_v
    if state is None:
        opened = None if y[0] <= low else np.nan
    else:
        if (state.channel, state.paths, state.setting) != (wave.channel, wave.paths, setting) or t[0] <= state.last_s:
            raise ValueError("Wrong discriminator history")
        t, y = np.r_[state.last_s, t], np.r_[setting.polarity*state.last_v, y]
        opened = state.raised_s
    if np.isnan(y).any() or gap_exceeded(t[:-1], t[1:], max_gap_s).any():
        raise ValueError("Discriminator history has a gap")
    rises, spans = [], []
    crossings = ((y[:-1] < high) & (y[1:] >= high)) | ((y[:-1] > low) & (y[1:] <= low))
    for i in np.flatnonzero(crossings):
        rising = y[i+1] >= high
        if rising != (opened is None):
            continue
        when = t[i+1]
        if setting.interpolate:
            level = high if rising else low
            when = t[i]+(t[i+1]-t[i])*((level-y[i])/(y[i+1]-y[i]))
        if rising:
            rises.append(when)
            opened = when
        else:
            if np.isfinite(opened):
                spans.append((opened, when))
            opened = None
    latch = Latch(wave.channel, wave.paths, setting, t[-1], wave.values[-1], opened)
    return Events(wave.channel, rises), tuple(spans), latch


def constant_fraction(wave, *, delay_s, fraction, arm_v, max_gap_s, polarity=1):
    """Delayed constant-fraction zero crossings in a covered record, armed on undelayed pulses."""
    _hardware(wave, "V")
    polarity = integer(polarity)
    delay_s, fraction, arm_v = map(real64, (delay_s, fraction, arm_v))
    if polarity not in (-1, 1) or not 0 < fraction < 1 or delay_s <= 0 or arm_v*polarity <= 0:
        raise ValueError("Specify positive delay, fraction and signed arming level")
    t, y = wave.time_s, wave.values*polarity
    if np.isnan(y).any() or gap_exceeded(t[:-1], t[1:], max_gap_s).any():
        raise ValueError("Include discriminator prehistory and uninterrupted pulses")
    # Both the original and shifted knots matter for a piecewise-linear crossing.
    knots = np.union1d(t[t >= t[0]+delay_s], (t+delay_s)[t+delay_s <= t[-1]])
    direct = np.interp(knots, t, y)
    diff = np.interp(knots-delay_s, t, y)-fraction*direct
    indices = np.flatnonzero((diff[:-1] < 0) & (diff[1:] >= 0))
    hits, start = [], 0
    for i in indices:
        hit = knots[i]+(knots[i+1]-knots[i])*(-diff[i])/(diff[i+1]-diff[i])
        if max(np.max(direct[start:i+1]), np.interp(hit, knots, direct)) >= arm_v*polarity:
            hits.append(hit)
        start = i+1
    return Events(wave.channel, hits)


class TimerState(NamedTuple):
    group: ReadoutGroup
    timer: Timer
    last_s: float
    until_s: float
    recorded: int


class Timing(NamedTuple):
    """Channels and integer codes are observable. Losses and input slots are simulation diagnostics."""
    channels: tuple
    ticks: np.ndarray
    accepted: tuple
    losses: tuple
    state: TimerState

    def relative_s(self, origin_tick):
        return relative_s(self.ticks, self.state.timer.clock, origin_tick)

    def observed(self, origin, *, start, stop, overflow=False):
        """Project one observed channel, including a silent input, after shared arbitration."""
        if origin.channel not in self.state.group.inputs:
            raise ValueError("Channel outside this readout group")
        mask = np.fromiter((c == origin.channel for c in self.channels), bool, len(self.ticks))
        return TimeCodes(origin, self.state.timer.clock, self.ticks[mask], start, stop, overflow)


def merge_events(packets):
    """Merge independent contributions on the same line before response or arbitration."""
    first, *rest = packets
    group = (first, *rest)
    if any(type(e) is not Events or e.scope != "hardware" or
           (e.channel, e.response, e.charge_c is None) !=
           (first.channel, first.response, first.charge_c is None) for e in group):
        raise ValueError("Require complete packets from the same physical output")
    times = np.concatenate([e.time_s for e in group])
    order = np.argsort(times, kind="stable")
    charges = None if first.charge_c is None else np.concatenate([e.charge_c for e in group])[order]
    return Events(first.channel, times[order], charges, response=first.response), immutable(order)


def record(group, inputs, timer, *, state, priority=None):
    """Recovery acts on physical times before encoding. Submit complete sets of equal times."""
    streams = group.ordered(inputs)
    if any(type(w) is not Events or w.scope != "hardware" or w.charge_c is not None for w in streams):
        raise ValueError("Require all actual logic edges before selection")
    order = group.inputs if priority is None else tuple(priority)
    if set(order) != set(group.inputs) or len(order) != len(group.inputs):
        raise ValueError("Specify the complete physical arbitration order")
    if state is None:
        state = TimerState(group, timer, -np.inf, -np.inf, 0)
    if state.group != group or state.timer != timer:
        raise ValueError("Wrong timer history")
    last, until, count = state.last_s, state.until_s, state.recorded
    rank = {name: i for i, name in enumerate(order)}
    rows = sorted((t, rank[w.channel], i) for w in streams for i, t in enumerate(w.time_s))
    if rows and rows[0][0] <= last:
        raise ValueError("Submit chronological blocks without splitting simultaneous edges")
    hits, ticks, losses = [], [], []
    for t, tied in groupby(rows, key=lambda row: row[0]):
        simultaneous = [(order[k], i) for _, k, i in tied]
        available = len(simultaneous) if timer.capacity is None else timer.capacity-count
        busy = t < until
        take = 0 if busy else min(available, 1 if timer.dead_s else len(simultaneous))
        if priority is None and 0 < take < len(simultaneous):
            raise ValueError("Simultaneous competition requires physical arbitration")
        if take:
            hits.extend(simultaneous[:take])
            ticks.extend([_tick(timer.clock, t)]*take)
            count += take
        reason = "dead" if busy or (take and timer.dead_s) else "capacity"
        losses.extend((*row, reason) for row in simultaneous[take:])
        last = t
        if not busy or timer.extending:
            until = t+timer.dead_s
            if timer.dead_s and (until == t or not np.isfinite(until)):
                raise ValueError("Unresolved recovery time")
    return Timing(tuple(k for k, _ in hits), immutable(np.asarray(ticks, dtype=np.int64)), tuple(hits),
                  tuple(losses), TimerState(group, timer, last, until, count))


def _tick(reference, time_s):
    """Use half-open bins with the exact represented edges of SampleClock."""
    dt, zero = reference.period_s, reference.epoch_s
    n = int(np.floor((time_s-zero)/dt))
    n += int(time_s >= zero+(n+1)*dt)-int(time_s < zero+n*dt)
    if not zero+n*dt <= time_s < zero+(n+1)*dt or not -(2**63) <= n < 2**63:
        raise ValueError("Unresolved timer bin, choose a nearer clock origin")
    return n


class Digitized(NamedTuple):
    codes: Waveform
    analog: Waveform
    overrange: np.ndarray
    first: int
    setting: Digitizer


def digitize(wave, setting, *, first, count, max_gap_s, jitter_s=None):
    """Offset binary floor quantization. Nominal ticks and actual sample centers stay distinct."""
    _hardware(wave, "V")
    nominal = t = setting.clock.times(first, count)
    if jitter_s is not None:
        if np.shape(jitter_s) != t.shape:
            raise ValueError("Require one timing deviation per sample")
        t = clock(t+jitter_s)
    width = setting.aperture_s
    v = (exposure_mean(wave, t-width/2, t+width/2, max_gap_s=max_gap_s) if width
         else sample(wave, t, max_gap_s=max_gap_s))
    lo, hi = setting.lower_v, setting.upper_v
    bins = 1 << setting.bits
    codes = np.floor((v-lo)/(hi-lo)*bins).clip(0, bins-1)
    clip = np.where(np.isnan(v), np.nan, (v >= hi).astype(float)-(v < lo))
    analog = Waveform(wave.channel, t, v, "V", width, scope="diagnostic", paths=wave.paths)
    return Digitized(Waveform(wave.channel, nominal, codes, "code", width), analog, immutable(clip), first, setting)


def integrate(wave, start_s, stop_s, *, max_gap_s, baseline_a, initial_c, limits_c=None):
    """One integrator. None resets per gate. A scalar carries charge across gates closed in between."""
    _hardware(wave, "A")
    a, b = clock(start_s), clock(stop_s)
    dq = (exposure_mean(wave, a, b, max_gap_s=max_gap_s)-real64(baseline_a))*(b-a)
    net = Intervals(wave.channel, a, b, dq, "C", scope="hardware" if limits_c is None else "diagnostic")
    lo, hi = (-np.inf, np.inf) if limits_c is None else vector(limits_c, 2)
    if lo >= hi:
        raise ValueError("Reversed saturation limits")
    history, level = [], 0. if initial_c is None else real64(initial_c)
    for change in dq:
        level = np.clip((0. if initial_c is None else level)+change, lo, hi)
        history.append(level)
    return net, Waveform(wave.channel, b, history, "C", paths=wave.paths)
