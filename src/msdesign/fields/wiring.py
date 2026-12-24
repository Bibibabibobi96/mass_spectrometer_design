"""Named independent inputs and the installed groups they drive."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import fsum
from types import MappingProxyType
from typing import get_args

import numpy as np

from ..geometry.electrodes import physical_name
from ..physics.quantities import Channel, array64, channel_key, real64
from .drive import Drive, PulseDrive, RFDrive, Ramp, SampledDrive, Segments, StaticDrive, breaks_s


@dataclass(frozen=True)
class Connection:
    offset_v: float
    gains: Mapping[Channel, float]

    def __post_init__(self):
        if not isinstance(self.gains, Mapping):
            raise ValueError("Specify wiring gains by independent input")
        gains = {channel_key(k): real64(v) for k, v in self.gains.items()}
        if not all(gains.values()):
            raise ValueError("Omit disconnected inputs")
        object.__setattr__(self, "offset_v", real64(self.offset_v))
        object.__setattr__(self, "gains", MappingProxyType(gains))


@dataclass(frozen=True)
class PhaseLock:
    """Independent carriers on the same oscillator epoch, with a fixed phase difference."""

    reference: Channel
    follower: Channel
    phase_rad: float = 0.

    def __post_init__(self):
        if channel_key(self.reference) == channel_key(self.follower):
            raise ValueError("Phase lock needs two distinct inputs")
        object.__setattr__(self, "phase_rad", real64(self.phase_rad))

    def require(self, channels, *, partial=False):
        def carrier(d):
            if (type(d) is Segments and len(d.pieces) == 2 and type(d.pieces[0]) is RFDrive
                    and d.pieces[0].stop_s == d.switches_s[0] and type(d.pieces[1]) in (SampledDrive, Ramp)
                    and d.pieces[1].breaks_s[0] == d.switches_s[0]):
                return d.pieces[0]
            return d

        a, b = (carrier(channels.get(k)) for k in (self.reference, self.follower))
        if partial and (a is None or b is None):
            if any(d is not None and type(d) is not RFDrive for d in (a, b)):
                raise ValueError("A locked supply requires an RF carrier")
            return
        if (type(a) is not RFDrive or type(b) is not RFDrive
                or a.frequency_hz != b.frequency_hz or a.time_zero_s != b.time_zero_s
                or a.waveform != b.waveform
                or a.phase_rad + self.phase_rad != b.phase_rad):
            raise ValueError("RF frequency, epoch, convention or phase violates fixed oscillator lock")


@dataclass(frozen=True)
class Wiring:
    """One affine row per group. A same-name input must enter its own row at unit gain."""

    rows: Mapping[Channel, Connection]
    locks: tuple[PhaseLock, ...] = ()

    def __post_init__(self):
        if not isinstance(self.rows, Mapping) or not self.rows:
            raise ValueError("Specify nonempty wiring by potential group")
        rows = {channel_key(k): v for k, v in self.rows.items()}
        if any(type(r) is not Connection for r in rows.values()):
            raise ValueError("Expected fixed connections")
        object.__setattr__(self, "rows", MappingProxyType(rows))
        object.__setattr__(self, "locks", tuple(self.locks))
        inputs = self.inputs
        if any(rows[k].gains.get(k) != 1. for k in rows.keys() & inputs):
            raise ValueError("Distinguish potential groups from independent inputs")
        if any(type(lock) is not PhaseLock or not {lock.reference, lock.follower} <= inputs
               for lock in self.locks):
            raise ValueError("Phase lock requires exposed inputs")

    @property
    def inputs(self):
        return {k for row in self.rows.values() for k in row.gains}

    def bind(self, channels):
        return DriveTable(channels, self)

    def settings(self, channels):
        """Validate a partial selection before determining any visible rows."""
        if not isinstance(channels, Mapping):
            raise ValueError("Specify drives by channel")
        return self.bind(channels) if channels.keys() == self.inputs else PartialDrives(channels, self)

    def preview(self, channels):
        """Only fully determined rows of an unfinished circuit. Never supply missing voltages."""
        table = self.settings(channels)
        if isinstance(table, DriveTable):
            return table
        keys = table.channels.keys()
        rows = {k: row for k, row in self.rows.items() if row.gains.keys() <= keys}
        if not rows:
            return None
        used = {k for row in rows.values() for k in row.gains}
        locks = tuple(t for t in self.locks if {t.reference, t.follower} <= used)
        return Wiring(rows, locks).bind({k: table.channels[k] for k in used})

    def input_order(self, groups):
        """Supplies in installed first-use order, including before binding a waveform."""
        return tuple(dict.fromkeys(k for g in groups for k in sorted(self.rows[g].gains)))

    def describe(self, group):
        row = self.rows[group]
        return physical_name(group) + f" <- {row.offset_v} V" + "".join(
            f" {gain:+}*{physical_name(k)}" for k, gain in sorted(row.gains.items()))

    @classmethod
    def direct(cls, instance, groups):
        keys = tuple((instance, g) for g in groups)
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate direct group")
        return cls({k: Connection(0., {k: 1.}) for k in keys})

    def referenced_to(self, platform):
        """Add one adjustable platform input to every local potential."""
        if channel_key(platform) in self.inputs or platform in self.rows:
            raise ValueError("Platform must be distinct from all local channels")
        return Wiring({k: Connection(r.offset_v, r.gains | {platform: 1.}) for k, r in self.rows.items()},
                      self.locks)

    @classmethod
    def join(cls, *parts, shared=(), locks=()):
        """Resolve explicit (target, source) pairs once, before a waveform is supplied."""
        rows, inputs, inherited = {}, set(), []
        for part in parts:
            if rows.keys() & part.rows.keys() or inputs & part.inputs:
                raise ValueError("Duplicate installed input or group")
            rows.update(part.rows)
            inputs.update(part.inputs)
            inherited.extend(part.locks)
        shared = tuple(shared)
        aliases = dict(shared)
        if (len(aliases) != len(shared) or not aliases.keys() <= inputs
                or not set(aliases.values()) <= inputs - aliases.keys()):
            raise ValueError("Shared supply must point directly to an exposed input")

        def source(k):
            return aliases.get(k, k)

        for key, row in rows.items():
            if aliases.keys().isdisjoint(row.gains):
                continue
            gains = {source(k): gain for k, gain in row.gains.items()}
            if len(gains) != len(row.gains):
                raise ValueError("Duplicate shared supply connection, combine gains explicitly")
            rows[key] = Connection(row.offset_v, gains)
        constraints = tuple(PhaseLock(source(t.reference), source(t.follower), t.phase_rad)
                            for t in inherited)
        return cls(rows, constraints + tuple(locks))


def _checked_channels(channels, wiring, *, partial=False):
    if not isinstance(channels, Mapping):
        raise ValueError("Specify drives by channel")
    items = {channel_key(k): d for k, d in channels.items()}
    if any(type(d) not in get_args(Drive) for d in items.values()):
        raise ValueError("Explicit voltage waveform required, use StaticDrive(0) for ground")
    if wiring is not None or partial:
        if type(wiring) is not Wiring:
            raise ValueError("Expected fixed wiring")
        inputs = wiring.inputs
        if partial:
            if extra := items.keys() - inputs:
                raise ValueError(f"Unbind unknown independent inputs: {sorted(extra)}")
            if inputs == items.keys():
                raise ValueError("Use a bound table for complete settings")
        elif items.keys() != inputs:
            raise ValueError(f"Wiring and inputs differ {sorted(inputs ^ items.keys())}")
        for lock in wiring.locks:
            lock.require(items, partial=partial)
    return MappingProxyType(items)


@dataclass(frozen=True)
class PartialDrives:
    """Unfinished installed settings. No group voltage or execution interface."""
    channels: Mapping[Channel, Drive]
    wiring: Wiring

    def __post_init__(self):
        object.__setattr__(self, "channels", _checked_channels(self.channels, self.wiring, partial=True))

    @property
    def missing(self):
        return self.wiring.inputs - self.channels.keys()


@dataclass(frozen=True)
class DriveTable:
    """Direct voltages, or one nonrecursive layer of named linear connections."""

    channels: Mapping[Channel, Drive]
    wiring: Wiring | None = None

    def __post_init__(self):
        object.__setattr__(self, "channels", _checked_channels(self.channels, self.wiring))

    @property
    def groups(self):
        return (self.channels if self.wiring is None else self.wiring.rows).keys()

    def input_order(self, groups):
        return tuple(groups) if self.wiring is None else self.wiring.input_order(groups)

    def describe(self, group):
        return physical_name(group) if self.wiring is None else self.wiring.describe(group)

    def selected(self, *channels):
        """Deliver just the named input waveforms, without their parent wiring."""
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("Select distinct input channels")
        return DriveTable({k: self.channels[k] for k in channels})

    def for_instance(self, instance):
        """Keep installed scope, resolving external supplies and retaining only internal locks."""
        if self.wiring is None or not instance:
            raise ValueError("Installed settings need a wiring design and instance")
        groups = [k for k in self.groups if k[0] == instance or k[0].startswith(instance + "/")]
        if not groups:
            raise KeyError(instance)
        return self.for_groups(groups)

    def for_groups(self, groups):
        """Evaluate only the requested outputs, irrespective of other waveforms' coverage."""
        groups = tuple(groups)
        if not groups or len(set(groups)) != len(groups):
            raise ValueError("Select distinct potential groups")
        if self.wiring is None:
            return self.selected(*groups)
        rows = {k: self.wiring.rows[k] for k in groups}
        used = {channel for row in rows.values() for channel in row.gains}
        locks = tuple(t for t in self.wiring.locks if {t.reference, t.follower} <= used)
        return Wiring(rows, locks).bind({k: self.channels[k] for k in sorted(used)})

    def require_channels(self, keys):
        difference = self.groups ^ set(keys)
        if difference:
            raise ValueError(f"Drive and response channels differ {sorted(difference)}")

    def updated(self, changes):
        changes = dict(changes)
        if not changes.keys() <= self.channels.keys():
            raise ValueError("Only bound channels may change")
        return replace(self, channels=self.channels | changes)

    @property
    def breaks_s(self):
        return breaks_s(self.channels.values())

    def _connect(self, values, *, increment=False):
        if self.wiring is None:
            return values
        return {key: real64(fsum([0. if increment else row.offset_v,
                                  *(gain*values[k] for k, gain in row.gains.items())]))
                for key, row in self.wiring.rows.items()}

    def voltages_v(self, time_s):
        t = real64(time_s)
        return self._connect({key: d.amplitude_v if type(d) is StaticDrive else real64(d.voltage_v(t))
                              for key, d in self.channels.items()})

    def series_v(self, times_s):
        """One drive table at paired instants. Keep the scalar wiring sum for each row."""
        times = array64(times_s)
        if times.ndim != 1 or not len(times):
            raise ValueError("Require a nonempty time series")
        if np.all(times == times[0]):
            return {k: np.broadcast_to(v, times.shape) for k, v in self.voltages_v(times[0]).items()}
        if self.wiring is None:
            return {k: array64(d.voltage_v(times)) for k, d in self.channels.items()}
        values = {k: np.empty_like(times) for k in self.groups}
        for i, t in enumerate(times):
            for k, v in self.voltages_v(t).items():
                values[k][i] = v
        return values

    def response_settings(self, reference_v, steps_v):
        """Physical electrode settings for baseline and one changed input per solve."""
        if set(reference_v) != self.channels.keys() or set(steps_v) != self.channels.keys():
            raise ValueError("Specify reference and nonzero step per input")
        base = {k: real64(v) for k, v in reference_v.items()}
        baseline = self._connect(base)
        endpoints = {}
        for key in base:
            value = real64(base[key]+real64(steps_v[key]))
            endpoint = self._connect(base | {key: value})
            if endpoint == baseline:
                raise ValueError("Response step did not change electrode voltage")
            endpoints[key] = endpoint
        return baseline, endpoints

    def input_responses(self, groups):
        """Physical offsets and unit increments in installed supply order, without waveform values."""
        groups = tuple(groups)
        if set(groups) != self.groups or len(groups) != len(self.groups):
            raise ValueError("Specify every installed group once")
        zero = dict.fromkeys(self.channels, 0.)
        return self._connect(zero), {
            key: self._connect(zero | {key: 1.}, increment=True) for key in self.input_order(groups)}

    def rectangular_basis(self):
        """One base setting plus a difference for each distinct finite pulse window."""
        baseline, windows = {}, {}
        for key, drive in self.channels.items():
            if isinstance(drive, StaticDrive):
                baseline[key] = drive.amplitude_v
            elif isinstance(drive, PulseDrive) and drive.stop_s is not None:
                baseline[key] = drive.bias_v
                edges = iter(drive.breaks_s)
                if drive.amplitude_v:
                    for window in zip(edges, edges):
                        windows.setdefault(window, {})[key] = drive.amplitude_v
            else:
                raise ValueError("Rectangular basis accepts only static and finite rectangular pulses")
        return self._connect(baseline), {
            edge: self._connect(dict.fromkeys(baseline, 0.) | entries, increment=True)
            for edge, entries in sorted(windows.items())}
