"""Independent diagnostics on existing maps, time samples and field observations."""

from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, real64
from .sensitivity import central_slopes


class SectionMaps(NamedTuple):
    local: np.ndarray
    cumulative: np.ndarray
    condition: np.ndarray


def section_maps(*, steps, scales, minus, plus, half_minus, half_plus, branches, rank_tolerance):
    """Paired probes in (sections, state, inputs) order. Normalized state units.

    Supply the reference path followed by one measured path per probe.
    Do not mix directions, passes or known loss branches.
    """
    size, tol = array64(scales), real64(rank_tolerance)
    n = len(steps)
    if not n or size.shape != (n,) or np.any(size <= 0) or not 0 < tol < 1:
        raise ValueError("Require a positive scale per independent state variable")
    paths = tuple(branches)
    if len(paths) != 4*n+1 or paths[0] is None or any(p != paths[0] for p in paths):
        raise ValueError("Require the same measured path at both perturbation scales")

    def columns(probes):
        values = array64(probes)
        if values.ndim != 3 or len(values) < 2 or values.shape[1:] != (n, n):
            raise ValueError("Expected section by state by paired input")
        return values.reshape(-1, n)

    slopes = central_slopes(steps=steps, minus=columns(minus), plus=columns(plus),
                            half_minus=columns(half_minus), half_plus=columns(half_plus))

    def maps(response):
        r = response.reshape(-1, n, n)*size/size[:, None]
        condition = np.linalg.cond(r[:-1])
        if np.any(condition*tol >= 1):
            raise ValueError("Unresolved incident section directions")
        local = np.linalg.solve(r[:-1].transpose(0, 2, 1), r[1:].transpose(0, 2, 1)).transpose(0, 2, 1)
        cumulative = np.empty_like(local)
        current = np.eye(n)
        for i, transfer in enumerate(local):
            current = transfer @ current
            cumulative[i] = current
        return SectionMaps(*map(immutable, (local, cumulative, condition)))

    return maps(slopes.coarse), maps(slopes.fine)


class Stability(NamedTuple):
    half_trace: float
    determinant: float
    status: str
    growth_per_cycle: float | None


def stability(matrix, *, error):
    """Uncoupled, lossless map. Error bounds the dimensionless determinant and half trace."""
    m, tol = array64(matrix), real64(error)
    if m.shape != (2, 2) or not 0 <= tol < 1:
        raise ValueError("Specify a two-state map and absolute numerical uncertainty")
    d, det = float(np.trace(m)/2), float(np.linalg.det(m))
    if not np.isfinite([d, det]).all() or abs(det-1) > tol:
        return Stability(d, det, "unresolved", None)
    if abs(d) < 1-tol:
        return Stability(d, det, "stable", 0.)
    if abs(d) > 1+tol:
        return Stability(d, det, "unstable", float(np.arccosh(abs(d))))
    if tol == 0 and abs(d) == 1:
        state = "periodic" if np.array_equal(m, d*np.eye(2)) else "linear_growth"
        return Stability(d, det, state, 0.)
    return Stability(d, det, "unresolved", None)


def electric_work_j(charge_c, positions_m, electric_v_m):
    """Cumulative trapezoidal line integral, one continuous observed path per call."""
    x, e = array64(positions_m), array64(electric_v_m)
    if x.ndim != 2 or x.shape != e.shape or x.shape[1] != 3 or len(x) < 2:
        raise ValueError("Pair each position with its actual field on one continuous visit")
    step = (e[:-1]+e[1:])*.5*np.diff(x, axis=0)
    return np.r_[0., real64(charge_c)*np.cumsum(step.sum(axis=1))]


class CarrierFit(NamedTuple):
    center: float
    drift_per_s: float
    cosine: float
    sine: float
    residual_rms: float


def carrier_fit(time_s, phase_rad, values):
    """One local window, unwrapped phase, linear slow motion plus one carrier."""
    t, p, y = map(array64, (time_s, phase_rad, values))
    if (t.ndim != 1 or t.shape != y.shape or t.shape != p.shape or len(t) < 5
            or np.any(np.diff(t) <= 0) or np.any(np.diff(p) <= 0)
            or np.max(np.diff(p)) >= np.pi or p[-1]-p[0] < 2*np.pi):
        raise ValueError("Require one or more resolved carrier cycles")
    span = t[-1]-t[0]
    basis = np.column_stack((np.ones_like(t), (t-t[0])/span-.5, np.cos(p), np.sin(p)))
    fit, _, rank, s = np.linalg.lstsq(basis, y, rcond=None)
    if rank != 4 or s[-1] < np.sqrt(np.finfo(float).eps)*s[0]:
        raise ValueError("Carrier cannot be separated from drift")
    return CarrierFit(fit[0], fit[1]/span, *fit[2:], np.sqrt(np.mean((basis@fit-y)**2)))
