"""Observable records and one-dimensional spectra. Coordinates refer to SI quantities."""

from dataclasses import dataclass, replace

import numpy as np

from ..physics.quantities import Axis, array64, immutable, integer, integers64, physical_axes, real64
from ..physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C
from ..physics.time import TickOrigin
from .acquisition import Origin

TIME_ORIGIN = Axis("time_origin", "s")
MASS = Axis("mass_per_charge", "kg/C")
THOMSON = ATOMIC_MASS_KG / ELEMENTARY_CHARGE_C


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
        # A hardware zero identifies an instant without rounding it to absolute seconds.
        coords = tuple((a, v if a == TIME_ORIGIN and type(v) is TickOrigin else _aligned(v, len(y)))
                       for a, v in self.coordinates)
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
