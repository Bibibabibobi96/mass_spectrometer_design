"""Linear ideal quadrupoles. Voltages are contributions on the positive x pair."""

from functools import lru_cache
from math import isclose, tau
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import mathieu_a, mathieu_b

from ...analysis.periodic import stability
from ...fields.drive import RFDrive, SampledDrive, StaticDrive, SumDrive
from ...physics.quantities import array64, integer, real64
from ...tracing.solvers.linear import linear_map


def quadrupole_scale_per_v(species, aperture_m, frequency_hz):
    r, f = real64(aperture_m), real64(frequency_hz)
    if min(r, f) <= 0 or not species.charge_c:
        raise ValueError("Require positive aperture, frequency and nonzero charge")
    return 4*species.charge_to_mass_c_kg/(r*tau*f)**2


class Mathieu(NamedTuple):
    a_x: float
    q_x: float

    @property
    def y(self):
        return -self.a_x, -self.q_x


def mathieu_parameters(species, *, aperture_m, dc_v, rf_peak_v, frequency_hz):
    k = quadrupole_scale_per_v(species, aperture_m, frequency_hz)
    if real64(rf_peak_v) < 0:
        raise ValueError("Specify a nonnegative peak referenced to cosine")
    return Mathieu(2*k*real64(dc_v), -k*real64(rf_peak_v))


def first_margin(a, q):
    """Vertical distance in a to the limiting curve, positive inside both planes."""
    q = np.abs(array64(q))
    return np.minimum(-mathieu_a(0, q), mathieu_b(1, q))-np.abs(array64(a))


def plane_margin(a, q, *, region):
    """Signed vertical margin within one Mathieu tongue interval [a_j, b_(j+1)]."""
    j = integer(region)
    if j < 0:
        raise ValueError("Intervals start at zero")
    a, q = array64(a), np.abs(array64(q))
    return np.minimum(a-mathieu_a(j, q), mathieu_b(j+1, q)-a)


@lru_cache(maxsize=1)
def first_tip():
    q = brentq(lambda x: mathieu_a(0, x)+mathieu_b(1, x), 0., 1., xtol=1.e-15)
    return Mathieu(float(mathieu_b(1, q)), q)


class Band(NamedTuple):
    q_enter: float
    q_leave: float

    @property
    def resolution(self):
        return (self.q_enter+self.q_leave)/(2*(self.q_leave-self.q_enter))

    @property
    def center_q(self):
        return 2*self.q_enter*self.q_leave/(self.q_enter+self.q_leave)


def stability_band(dc_per_peak):
    """First region only. Zero lower q gives an unbounded high mass end."""
    slope = 2*abs(real64(dc_per_peak))
    a, q = first_tip()
    if slope >= a/q:
        raise ValueError("No open first-region passband")
    lo = brentq(lambda u: (-mathieu_a(0, u)/u if u else 0.)-slope, 0., q, xtol=1.e-15)
    hi = brentq(lambda u: mathieu_b(1, u)-slope*u, q, 1., xtol=1.e-15)
    if hi-lo <= 32*np.spacing(hi):
        raise ArithmeticError("Unresolved first-region width")
    return Band(lo, hi)


def _cycles(drive, start, period):
    terms = drive.terms if type(drive) is SumDrive else (drive,)
    hold = True
    for term in terms:
        if type(term) is StaticDrive:
            continue
        if type(term) is RFDrive and term.stop_s is None and type(term.amplitude_v) is float:
            cycles = period/term.period_s
            hold = False
        elif type(term) is SampledDrive:
            if start < term.breaks_s[0] or start+period > term.breaks_s[-1]:
                raise ValueError("The chosen reference cycle exceeds the measured record")
            cycles = period/(term.time_s[-1]-term.time_s[0])
            hold &= term.interpolation == "hold"
        else:
            raise ValueError("Require fixed carriers or explicitly repeated samples")
        if round(cycles) < 1 or not isclose(cycles, round(cycles), rel_tol=0., abs_tol=8*np.spacing(cycles)):
            raise ValueError("Specify the common period of all carriers")
    return hold


def quadrupole_maps(species, drive, *, aperture_m, start_s, duration_s, max_step_s, period_s=None):
    """Two endpoint maps in (m, m/s). Only explicitly repeat a known coefficient period."""
    r, start, dt = map(real64, (aperture_m, start_s, duration_s))
    if r <= 0 or dt < 0 or (dt and start+dt <= start):
        raise ValueError("Check aperture and representable time range")
    full, tail, hold = 0, dt, False
    if period_s is not None:
        period = real64(period_s)
        if period <= 0 or start+period <= start:
            raise ValueError("Specify a resolvable positive period")
        hold = _cycles(drive, start, period)
        full, tail = divmod(dt, period)
        if type(drive) is SampledDrive or type(drive) is SumDrive:
            for d in getattr(drive, "terms", (drive,)):
                if type(d) is SampledDrive and start+dt > d.breaks_s[-1]:
                    raise ValueError("Cannot extrapolate a finite record")
    maps = []
    for sign in (1, -1):
        def propagate(t):
            return linear_map(drive, scale_s2_v=sign*2*species.charge_to_mass_c_kg/r**2,
                              start_s=start, stop_s=start+t, max_step_s=max_step_s,
                              piecewise_constant=hold)
        result = propagate(tail)
        if full:
            result = result @ np.linalg.matrix_power(propagate(period), int(full))
        if not np.isfinite(result).all():
            raise ArithmeticError("Unresolved long-time propagation")
        maps.append(result)
    return tuple(maps)


def cycle_stability(species, drive, *, aperture_m, start_s, period_s, max_step_s, error):
    """Diagnose the infinite repetition of this cycle, not survival in a finite instrument."""
    maps = quadrupole_maps(species, drive, aperture_m=aperture_m, start_s=start_s,
                           duration_s=period_s, period_s=period_s, max_step_s=max_step_s)
    return tuple(stability(m, error=error) for m in maps)
