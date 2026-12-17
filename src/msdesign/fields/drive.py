"""Prescribed group voltages on the absolute experiment clock."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import pi
from types import MappingProxyType
from typing import get_args

import numpy as np

from ..physics.quantities import array64, integer, real64


@dataclass(frozen=True)
class StaticDrive:
    amplitude_v: float
    breaks_s = ()

    def __post_init__(self):
        object.__setattr__(self, "amplitude_v", real64(self.amplitude_v))

    def voltage_v(self, time_s):
        if np.isscalar(time_s):
            real64(time_s)
            return self.amplitude_v
        return np.full_like(array64(time_s), self.amplitude_v)


@dataclass(frozen=True)
class RFDrive:
    """One group's zero-to-peak carrier. Stopping it leaves independent DC terms intact."""

    amplitude_v: float
    frequency_hz: float
    phase_rad: float = 0.0
    time_zero_s: float = 0.0
    waveform: str = "sine"
    polarity: int = 1
    stop_s: float | None = None

    def __post_init__(self):
        for name in ("amplitude_v", "frequency_hz", "phase_rad", "time_zero_s"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        object.__setattr__(self, "polarity", integer(self.polarity))
        if self.stop_s is not None:
            object.__setattr__(self, "stop_s", real64(self.stop_s))
        if self.amplitude_v < 0 or self.frequency_hz <= 0 or self.polarity not in (-1, 1):
            raise ValueError("RF 振幅须非负，频率须为正，极性须为 ±1")
        if type(self.waveform) is not str or self.waveform not in ("sine", "cosine"):
            raise ValueError("RF 波形须为 sine 或 cosine")

    @property
    def period_s(self):
        return 1.0 / self.frequency_hz

    @property
    def breaks_s(self):
        return () if self.stop_s is None else (self.stop_s,)

    def voltage_v(self, time_s):
        t = array64(time_s)
        phase = 2*pi*self.frequency_hz*(t-self.time_zero_s) + self.phase_rad
        wave = np.sin if self.waveform == "sine" else np.cos
        v = self.polarity*self.amplitude_v*wave(phase)
        return v if self.stop_s is None else np.where(t < self.stop_s, v, 0.)[()]

    def with_amplitude_v(self, amplitude_v):
        return replace(self, amplitude_v=amplitude_v)


@dataclass(frozen=True)
class PulseDrive:
    """Add amplitude on [start, stop). An explicit None stop denotes a lasting step."""

    amplitude_v: float
    start_s: float
    stop_s: float | None
    bias_v: float = 0.0

    def __post_init__(self):
        for name in ("amplitude_v", "start_s", "bias_v"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.stop_s is not None:
            object.__setattr__(self, "stop_s", real64(self.stop_s))
            if self.start_s >= self.stop_s:
                raise ValueError("脉冲起始须早于结束")
        real64(self.bias_v + self.amplitude_v)

    @property
    def breaks_s(self):
        return (self.start_s,) if self.stop_s is None else (self.start_s, self.stop_s)

    def voltage_v(self, time_s):
        t = array64(time_s)
        on = t >= self.start_s
        if self.stop_s is not None:
            on = on & (t < self.stop_s)
        return self.bias_v + self.amplitude_v*on


@dataclass(frozen=True)
class CubicRamp:
    """Hold both endpoints, with zero slope at each end of the transition."""

    start_s: float
    stop_s: float
    start_v: float
    stop_v: float

    def __post_init__(self):
        for name in ("start_s", "stop_s", "start_v", "stop_v"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.start_s >= self.stop_s:
            raise ValueError("过渡起始须早于结束")

    @property
    def breaks_s(self):
        return self.start_s, self.stop_s

    def voltage_v(self, time_s):
        u = np.clip((array64(time_s)-self.start_s)/(self.stop_s-self.start_s), 0., 1.)
        s = u*u*(3-2*u)
        return (1-s)*self.start_v + s*self.stop_v


def breaks_s(drives):
    """Absolute times to split steps. Coincident edges have one right-hand state."""
    return tuple(sorted({t for drive in drives for t in drive.breaks_s}))


Elementary = StaticDrive | RFDrive | PulseDrive | CubicRamp


@dataclass(frozen=True)
class SumDrive:
    """A flat sum, for example DC bias, quenchable RF and a delayed extraction pulse."""

    terms: tuple[Elementary, ...]

    def __post_init__(self):
        terms = tuple(self.terms)
        if not terms or any(type(d) not in get_args(Elementary) for d in terms):
            raise ValueError("电压叠加须使用非空的一层基本波形")
        object.__setattr__(self, "terms", terms)

    @property
    def breaks_s(self):
        return breaks_s(self.terms)

    def voltage_v(self, time_s):
        return sum(d.voltage_v(time_s) for d in self.terms)


Drive = Elementary | SumDrive
Channel = tuple[str, str]


def channel_key(key):
    if type(key) is not tuple or len(key) != 2 or any(type(s) is not str or not s.strip() for s in key):
        raise ValueError("通道须由实例名和局部通道名共同指定")
    return key


@dataclass(frozen=True)
class DriveTable:
    """Each channel identifies an installed group or a declared response mode."""

    channels: Mapping[Channel, Drive]

    def __post_init__(self):
        if not isinstance(self.channels, Mapping):
            raise ValueError("须按通道名提供驱动")
        items = {channel_key(k): d for k, d in self.channels.items()}
        if any(type(d) not in get_args(Drive) for d in items.values()):
            raise ValueError("各通道须显式指定电压波形，接地使用 StaticDrive(0)")
        object.__setattr__(self, "channels", MappingProxyType(items))

    def require_channels(self, keys):
        difference = self.channels.keys() ^ set(keys)
        if difference:
            raise ValueError(f"驱动与响应通道不对应 {sorted(difference)}")

    def updated(self, changes):
        changes = dict(changes)
        if not changes.keys() <= self.channels.keys():
            raise ValueError("只能更改已绑定的通道")
        return DriveTable(self.channels | changes)

    @property
    def breaks_s(self):
        return breaks_s(self.channels.values())

    def voltages_v(self, time_s):
        t = real64(time_s)
        return {key: d.amplitude_v if type(d) is StaticDrive else real64(d.voltage_v(t))
                for key, d in self.channels.items()}

    def rectangular_basis(self):
        """One base setting plus a difference for each distinct finite pulse window."""
        baseline, windows = {}, {}
        for key, drive in self.channels.items():
            if isinstance(drive, StaticDrive):
                baseline[key] = drive.amplitude_v
            elif isinstance(drive, PulseDrive) and drive.stop_s is not None:
                baseline[key] = drive.bias_v
                if drive.amplitude_v:
                    windows.setdefault((drive.start_s, drive.stop_s), {})[key] = drive.amplitude_v
            else:
                raise ValueError("矩形响应分解只支持静态或有限矩形脉冲")
        return baseline, {edge: dict.fromkeys(baseline, 0.) | entries
                          for edge, entries in sorted(windows.items())}

