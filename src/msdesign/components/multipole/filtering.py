"""First-region design in SI and finite-device mass responses on an explicit mass axis."""

from math import inf, tau
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq

from ...analysis.peaks import peak_width
from ...physics.quantities import array64, immutable, integer, real64
from .stability import Band, _factor, first_tip, stability_band


class FilterSetting(NamedTuple):
    rf_peak_v: float
    dc_v: float
    band: Band


def mass_window_kg_c(*, aperture_m, frequency_hz, rf_peak_v, dc_v):
    """Bounds of the first stable m/|Q| interval, excluding both boundaries."""
    r, f, peak, dc = map(real64, (aperture_m, frequency_hz, rf_peak_v, dc_v))
    if min(r, f, peak) <= 0:
        raise ValueError("Positive radius, frequency and peak required")
    band = stability_band(dc/peak)
    c = 4*peak/(r*tau*f)**2
    return c/band.q_leave, c/band.q_enter if band.q_enter else inf


def filter_setting(species, *, aperture_m, frequency_hz, stability_resolution):
    """Center at the arithmetic midpoint of mass edges. Positive x DC for positive ions."""
    target = real64(stability_resolution)
    if target <= .5:
        raise ValueError("Require a bounded positive mass interval")
    a, q = first_tip()

    def residual(k):
        if k >= a/(2*q):
            return 1.
        left, right = stability_band(k)
        return (left+right)/(2*target)-(right-left)

    ratio = brentq(residual, 0., a/(2*q), xtol=1.e-16)
    band = stability_band(ratio)
    k = _factor(species, aperture_m, frequency_hz)
    peak = band.center_q/abs(k)
    dc = ratio*band.center_q/k
    lo, hi = mass_window_kg_c(aperture_m=aperture_m, frequency_hz=frequency_hz,
                              rf_peak_v=peak, dc_v=dc)
    if not (np.isclose((hi+lo)/2*abs(species.charge_to_mass_c_kg), 1., rtol=1e-11, atol=0.)
            and np.isclose((hi+lo)/(2*(hi-lo)), target, rtol=1e-8, atol=0.)):
        raise ArithmeticError("Resolution not representable at the requested operating point")
    return FilterSetting(peak, dc, band)


class MassResponse(NamedTuple):
    mass_kg_c: np.ndarray
    totals: tuple
    scan: str

    @property
    def bounds(self):
        return immutable(np.array([t.bounds for t in self.totals]))

    def peak(self, *, background, fraction=.5):
        lo, hi = self.bounds.T
        if not np.array_equal(lo, hi):
            raise ValueError("Resolve transmission before reporting a peak")
        return peak_width(self.mass_kg_c, lo, background=background, fraction=fraction)

    def leakage(self, *, target_row, interference_row, incident_ratio):
        """Bounds on interference relative to transmitted target, before detector effects."""
        ratio = real64(incident_ratio)
        target_row, interference_row = integer(target_row), integer(interference_row)
        if (ratio < 0 or self.scan != "species" or target_row == interference_row
                or not all(0 <= i < len(self.totals) for i in (target_row, interference_row))):
            raise ValueError("Compare distinct species at one setting, with nonnegative abundance")
        target, other = self.bounds[[target_row, interference_row]]
        if target[1] == 0:
            raise ValueError("No transmitted reference")
        hi = ratio*other[1]
        return ratio*other[0]/target[1], (hi/target[0] if target[0] else inf) if hi else 0.


def mass_response(mass_kg_c, outcomes, *, scan):
    """One exhaustive original population per point. Calibration precedes this operation."""
    x = array64(mass_kg_c)
    rows = tuple(outcomes)
    if (scan not in ("species", "settings", "dynamic") or x.ndim != 1
            or len(x) != len(rows) or not len(x) or np.any(x <= 0) or np.any(np.diff(x) <= 0)):
        raise ValueError("Align outcomes with increasing positive mass coordinates and scan type")
    totals = tuple(row.totals() for row in rows)
    if any(t.bounds is None for t in totals):
        raise ValueError("Each point needs positive incident weight")
    return MassResponse(immutable(x), totals, scan)
