"""Observable records and one-dimensional spectra. Coordinates refer to SI quantities."""

from bisect import bisect_left
from dataclasses import dataclass, replace

import numpy as np

from .quantities import Axis, Channel, array64, channel_key, immutable, integer, integers64, physical_axes, real64
from .signals import PulseTimes, SampleClock
from .species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C

MASS = Axis("mass_per_charge", "kg/C")
THOMSON = ATOMIC_MASS_KG / ELEMENTARY_CHARGE_C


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


def relative_s(ticks, clock, origin_tick):
    zero = integer(origin_tick)
    delta = np.fromiter((integer(x)-zero for x in ticks), dtype=float, count=len(ticks))
    if np.any(np.abs(delta) >= 2**53):
        raise ValueError("Select a closer local tick origin before conversion to seconds")
    return immutable(array64(delta*clock.period_s))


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
                or type(self.overflow) is not bool or not isinstance(self.clock, SampleClock)
                or start >= stop or np.any(t[1:] < t[:-1])
                or (t.size and (int(t[0]) < start or int(t[-1]) >= stop))):
            raise ValueError("Require ordered records inside the stated acquisition")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "stop", stop)
        object.__setattr__(self, "ticks", t)

    def relative_s(self, origin_tick):
        return relative_s(self.ticks, self.clock, origin_tick)

    def pulse_times(self, origin_tick):
        """For a recorded drive monitor only. Keep trigger quantization in the error budget."""
        if self.overflow:
            raise ValueError("Incomplete trigger history")
        span = relative_s((self.start, self.stop), self.clock, origin_tick)
        return PulseTimes(self.origin.channel, self.relative_s(origin_tick), (span,))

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


def _aligned(value, n):
    if np.ndim(value) == 0:
        return real64(value)
    column = array64(value)
    if column.shape != (n,):
        raise ValueError("One coordinate per reading required")
    return immutable(column)


@dataclass(frozen=True, eq=False)
class Spectrum:
    """One analysis coordinate. Other quantities can be constant or aligned by row."""
    axis: Axis
    x: np.ndarray
    values: np.ndarray
    unit: str
    measure: str
    origins: tuple[Origin, ...] = ()
    condition: str | None = None
    polarity: int | None = None
    exposure_s: float | np.ndarray | None = None
    coordinates: tuple[tuple[Axis, object], ...] = ()
    flags: tuple[tuple[str, np.ndarray], ...] = ()
    processing: tuple[str, ...] = ()

    def __post_init__(self):
        kinds = {SampledSpectrum: ("sample", "mean", "amplitude", "power", "total", "rate"),
                 BinnedSpectrum: ("total", "density", "rate"),
                 CentroidSpectrum: ("height", "area", "unknown")}
        if self.measure not in kinds.get(type(self), ()) or not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Specify a representation, signal unit and compatible measure")
        x = array64(self.x)
        y = (integers64(self.values) if self.unit == "count" and self.measure == "total"
             else immutable(array64(self.values, allow_missing=True)))
        if self.unit == "count" and np.any(y < 0):
            raise ValueError("Negative counts")
        if y.ndim != 1 or x.shape != (len(y)+isinstance(self, BinnedSpectrum),):
            raise ValueError("Specify positions, or one extra edge for bin totals and densities")
        if not isinstance(self, CentroidSpectrum) and x.size > 1 and not (
                np.all(x[1:] > x[:-1]) or np.all(x[1:] < x[:-1])):
            raise ValueError("Separate distinct scan directions or branches")
        coords = tuple((a, _aligned(v, len(y))) for a, v in self.coordinates)
        physical_axes([self.axis, *(a for a, _ in coords)])
        if self.axis.quantity == MASS.quantity and (self.axis.unit != MASS.unit or np.any(x <= 0)):
            raise ValueError("Positive mass per charge in kg/C required")
        origins = tuple(self.origins)
        if len(set(origins)) != len(origins) or not all(isinstance(o, Origin) for o in origins):
            raise ValueError("Repeated or invalid source")
        if self.polarity is not None and integer(self.polarity) not in (-1, 1):
            raise ValueError("Specify positive or negative polarity")
        if self.condition is not None and (not isinstance(self.condition, str) or not self.condition.strip()):
            raise ValueError("Specify a work condition")
        flags = tuple((reason, integers64(rows)) for reason, rows in self.flags)
        for reason, rows in flags:
            if not isinstance(reason, str) or not reason.strip() or np.any((rows < 0) | (rows >= len(y))):
                raise ValueError("Flag outside the record")
        steps = tuple(self.processing)
        if isinstance(self.processing, str) or not all(isinstance(p, str) and p.strip() for p in steps):
            raise ValueError("Specify the processing history as individual descriptions")
        if self.exposure_s is not None:
            exposure = _aligned(self.exposure_s, len(y))
            if np.any(exposure <= 0):
                raise ValueError("Known exposure must be positive")
            object.__setattr__(self, "exposure_s", exposure)
        object.__setattr__(self, "origins", origins)
        object.__setattr__(self, "x", immutable(x))
        object.__setattr__(self, "values", y)
        object.__setattr__(self, "coordinates", coords)
        object.__setattr__(self, "flags", tuple((reason, rows) for reason, rows in flags if rows.size))
        object.__setattr__(self, "processing", steps)

    @property
    def positions(self):
        if isinstance(self, BinnedSpectrum):
            return self.x[:-1] + .5*np.diff(self.x)
        return self.x

    def section(self, start, stop):
        """Half-open selection by row. Keep the actual bounding edges and aligned metadata."""
        start, stop = integer(start), integer(stop)
        if not 0 <= start <= stop <= len(self.values):
            raise ValueError("Section outside the spectrum")
        def cut(v):
            return v[start:stop] if isinstance(v, np.ndarray) else v
        flags = ((f, i[(i >= start) & (i < stop)]-start) for f, i in self.flags)
        return replace(self, x=self.x[start:stop+isinstance(self, BinnedSpectrum)], values=cut(self.values),
                       processing=self.processing+(f"rows [{start}, {stop})",),
                       flags=tuple(flags), exposure_s=cut(self.exposure_s),
                       coordinates=tuple((a, cut(v)) for a, v in self.coordinates))


class SampledSpectrum(Spectrum):
    """Samples in acquisition order, including descending scans."""


class BinnedSpectrum(Spectrum):
    """Integrals, rates or densities with physical bin edges."""


class CentroidSpectrum(Spectrum):
    """Reported peak list. Position and intensity conventions may be unknown."""
