"""Named independent inputs and the installed groups they drive."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import fsum
from types import MappingProxyType
from typing import get_args

from ..physics.quantities import real64
from .drive import Drive, PulseDrive, RFDrive, StaticDrive, breaks_s


Channel = tuple[str, str]


def channel_key(key):
    if type(key) is not tuple or len(key) != 2 or any(type(s) is not str or not s.strip() for s in key):
        raise ValueError("Channel requires instance and local name")
    return key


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

    def require(self, channels):
        a, b = channels.get(self.reference), channels.get(self.follower)
        if (type(a) is not RFDrive or type(b) is not RFDrive
                or a.frequency_hz != b.frequency_hz or a.time_zero_s != b.time_zero_s
                or a.phase_rad + self.phase_rad != b.phase_rad):
            raise ValueError("RF frequency, epoch or phase violates fixed oscillator lock")


@dataclass(frozen=True)
class Wiring:
    """Fixed affine rows. Keys in the input and group spaces can coincide only for direct wiring."""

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
        if any(rows[k] != Connection(0., {k: 1.}) for k in rows.keys() & inputs):
            raise ValueError("Distinguish potential groups from independent inputs")
        if any(type(lock) is not PhaseLock or not {lock.reference, lock.follower} <= inputs
               for lock in self.locks):
            raise ValueError("Phase lock requires exposed inputs")

    @property
    def inputs(self):
        return {k for row in self.rows.values() for k in row.gains}

    def bind(self, channels):
        return DriveTable(channels, self.rows, self.locks)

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
            gains = {source(k): gain for k, gain in row.gains.items()}
            if len(gains) != len(row.gains):
                raise ValueError("Duplicate shared supply connection, combine gains explicitly")
            rows[key] = Connection(row.offset_v, gains)
        constraints = tuple(PhaseLock(source(t.reference), source(t.follower), t.phase_rad)
                            for t in inherited)
        return cls(rows, constraints + tuple(locks))


@dataclass(frozen=True)
class DriveTable:
    """Direct voltages, or one nonrecursive layer of named linear connections."""

    channels: Mapping[Channel, Drive]
    wiring: Mapping[Channel, Connection] | None = None
    locks: tuple[PhaseLock, ...] = ()

    def __post_init__(self):
        if not isinstance(self.channels, Mapping):
            raise ValueError("Specify drives by channel")
        items = {channel_key(k): d for k, d in self.channels.items()}
        if any(type(d) not in get_args(Drive) for d in items.values()):
            raise ValueError("Explicit voltage waveform required, use StaticDrive(0) for ground")
        object.__setattr__(self, "channels", MappingProxyType(items))
        object.__setattr__(self, "locks", tuple(self.locks))
        if self.wiring is not None:
            fixed = Wiring(self.wiring, self.locks)
            if fixed.inputs != items.keys():
                raise ValueError(f"Wiring and inputs differ {sorted(fixed.inputs ^ items.keys())}")
            object.__setattr__(self, "wiring", fixed.rows)
        for lock in self.locks:
            if type(lock) is not PhaseLock:
                raise ValueError("Expected oscillator lock")
            lock.require(items)

    @property
    def groups(self):
        return (self.channels if self.wiring is None else self.wiring).keys()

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
                for key, row in self.wiring.items()}

    def voltages_v(self, time_s):
        t = real64(time_s)
        return self._connect({key: d.amplitude_v if type(d) is StaticDrive else real64(d.voltage_v(t))
                              for key, d in self.channels.items()})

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
