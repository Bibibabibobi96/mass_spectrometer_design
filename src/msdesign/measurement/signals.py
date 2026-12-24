"""Measured quantities in experiment time. No equipment behavior or file access."""

from dataclasses import dataclass, field, replace
from typing import Literal, get_args

import numpy as np

from ..physics.quantities import Channel, channel_key, column64, integers64, real64, real_fields
from ..physics.time import clock
from .response import ResponseScope, check_chain

_SCOPES = ("hardware", "selected", "expectation", "diagnostic")


@dataclass(frozen=True, eq=False)
class Events:
    """Ordered contributions. Expected charges are linear inputs only, never logic edges."""
    channel: Channel
    time_s: np.ndarray
    charge_c: np.ndarray | None = None
    scope: str = "hardware"
    response: tuple[ResponseScope, ...] = ()

    def __post_init__(self):
        channel_key(self.channel)
        object.__setattr__(self, "time_s", clock(self.time_s, events=True))
        if self.scope not in ("hardware", "selected") and not (
                self.scope == "expectation" and self.charge_c is not None):
            raise ValueError("Specify hardware, selected or expected charge contributions")
        if self.charge_c is not None:
            object.__setattr__(self, "charge_c", column64(self.charge_c, self.time_s.shape))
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
        object.__setattr__(self, "values", column64(self.values, self.time_s.shape, allow_missing=True))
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
        values = integers64(self.values) if self.unit == "count" else column64(self.values, a.shape, allow_missing=True)
        if self.unit == "count" and (values.shape != a.shape or np.any(values < 0)):
            raise ValueError("Require one nonnegative integer count per exposure")
        object.__setattr__(self, "values", values)

    def mean_current(self):
        if self.unit != "C":
            raise ValueError("Expected charge per exposure")
        return replace(self, values=self.values/(self.stop_s-self.start_s), unit="A")


ImpulseUnit = Literal["1/s", "V/C"]


@dataclass(frozen=True, eq=False)
class Impulse:
    """Piecewise linear response per input coulomb, zero outside declared support."""
    lag_s: np.ndarray
    values: np.ndarray = field(metadata={"unit": lambda x: x.unit})
    unit: ImpulseUnit
    scope: ResponseScope

    def __post_init__(self):
        lag = clock(self.lag_s)
        if lag.size < 2 or lag[0] < 0 or self.unit not in get_args(ImpulseUnit) or type(self.scope) is not ResponseScope:
            raise ValueError("Specify a causal calibrated current or voltage impulse with provenance")
        object.__setattr__(self, "lag_s", lag)
        object.__setattr__(self, "values", column64(self.values, lag.shape))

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
