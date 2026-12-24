"""Diagnostics on existing, ordered SI samples. No field callbacks or propagation."""

from typing import NamedTuple

import numpy as np

from ...physics.kinematics import lorentz_per_charge
from ...physics.quantities import array64, immutable, real64
from ..statistics import weighted_quantiles


def _aligned(a, b):
    if (not np.array_equal(a.positions_m, b.positions_m) or not np.array_equal(
            np.broadcast_to(a.time_s, a.status.shape), np.broadcast_to(b.time_s, b.status.shape))):
        raise ValueError("Require the same physical positions, order and clock")


class Difference(NamedTuple):
    signed: np.ndarray
    magnitude: np.ndarray
    common: np.ndarray
    only_left: np.ndarray
    only_right: np.ndarray
    changed_status: np.ndarray
    mean: np.ndarray | None
    rms: float | None
    peak_index: tuple | None
    quantiles: np.ndarray | None

    def relative(self, scale):
        scale = real64(scale)
        if scale <= 0:
            raise ValueError("Provide an independent positive scale")
        return self.signed/scale


def compare_fields(reference, candidate, *, weights=None, probabilities=(), gauge_v=0., gauge_basis=None):
    """Candidate minus reference, less the declared candidate voltage offset."""
    _aligned(reference, candidate)
    offset = real64(gauge_v)
    scalar = reference.quantity == "potential_v"
    if reference.quantity != candidate.quantity or reference.side != candidate.side:
        raise ValueError("Compare the same quantity and side, use a jump for interfaces")
    if offset and not (scalar and gauge_basis and gauge_basis.strip()):
        raise ValueError("A constant voltage change requires an explicit physical basis")
    a, b = reference.valid, candidate.valid
    common = a & b
    w = np.ones(common.shape) if weights is None else array64(weights)
    if w.shape != common.shape or np.any(w < 0):
        raise ValueError("One nonnegative weight per site")
    delta = immutable(np.asarray(candidate.values-reference.values-offset))
    size = immutable(np.asarray(abs(delta) if scalar else np.linalg.norm(delta, axis=-1)))
    use = common & (w > 0)
    mean = rms = peak = quantiles = None
    if use.any():
        weight = w[use]
        mean = immutable(np.asarray(np.average(delta[use], weights=weight, axis=0)))
        rms = float(np.sqrt(np.average(size[use]**2, weights=weight)))
        peak = np.unravel_index(np.argmax(np.where(use, size, -1.)), size.shape)
        quantiles = immutable(weighted_quantiles(size[use], weights=weight, probabilities=probabilities))
    return Difference(delta, size, common, a & ~b, b & ~a, reference.status != candidate.status,
                      mean, rms, peak, quantiles)


class Minima(NamedTuple):
    indices: np.ndarray
    residual: np.ndarray
    bounded: np.ndarray
    within_tolerance: np.ndarray


def sampled_minima(residual, *, tolerance):
    """All local minima on an ordered line or section. No interpolation across missing neighbors."""
    from scipy.ndimage import minimum_filter

    x = array64(residual, allow_missing=True)
    tol = real64(tolerance)
    if x.ndim not in (1, 2) or not x.size or np.any(x < 0) or tol < 0:
        raise ValueError("Supply a nonnegative residual and absolute tolerance")
    finite = np.isfinite(x)
    low = minimum_filter(np.where(finite, x, np.inf), size=3, mode="constant", cval=np.inf)
    rows = finite & (x == low)
    interior = minimum_filter(finite, size=3, mode="constant", cval=0)
    return Minima(immutable(np.argwhere(rows)), immutable(x[rows]), interior[rows], x[rows] <= tol)


def _complete(samples, quantity):
    if samples.quantity != quantity or not samples.valid.all():
        raise ValueError(f"Require uninterrupted {quantity} coverage")
    return samples.values


def electric_work_j(charge_c, positions_m, electric_v_m):
    """Cumulative trapezoidal line integral, one continuous observed path per call."""
    x, e = array64(positions_m), array64(electric_v_m)
    if x.ndim != 2 or x.shape != e.shape or x.shape[1] != 3 or len(x) < 2:
        raise ValueError("Pair each position with its actual field on one continuous visit")
    step = (e[:-1]+e[1:])*.5*np.diff(x, axis=0)
    return np.r_[0., real64(charge_c)*np.cumsum(step.sum(axis=1))]


def potential_change_v(electric):
    """For a conservative field. Along a moving particle use electric_work_j instead."""
    electric.snapshot_time_s()
    e = _complete(electric, "electric_v_m")
    return -electric_work_j(1., electric.positions_m, e)


def directional_field_v_m(first, second, direction):
    """Mean electrostatic field along each parallel chord, with a signed unit direction."""
    a, b = (_complete(x, "potential_v") for x in (first, second))
    if (a.shape != b.shape or first.condition != second.condition or first.source != second.source
            or first.side != second.side or first.snapshot_time_s() != second.snapshot_time_s()):
        raise ValueError("Require one potential snapshot, stage and side")
    n = array64(direction)
    if n.shape != (3,) or abs(np.linalg.norm(n)-1.) > 1e-12:
        raise ValueError("Specify a unit direction")
    delta = second.positions_m-first.positions_m
    step = delta @ n
    scale = np.linalg.norm(np.abs(first.positions_m)+np.abs(second.positions_m), axis=-1)
    rounding = 16*np.finfo(float).eps*scale
    if np.any(abs(step) <= rounding) or np.any(np.linalg.norm(np.cross(delta, n), axis=-1) > rounding):
        raise ValueError("Use distinct stations at fixed transverse coordinates")
    return (a-b)/step


def flux(samples, oriented_areas_m2):
    """Outward area vectors include quadrature weights. Surface closure is a caller hypothesis."""
    if samples.quantity not in ("electric_v_m", "magnetic_t"):
        raise ValueError("Flux requires vector samples")
    samples.snapshot_time_s()
    v = _complete(samples, samples.quantity)
    areas = array64(oriented_areas_m2)
    if areas.shape != v.shape:
        raise ValueError("One oriented area per vector")
    return float(np.sum(areas*v))


def interface_jump(before, after, normal):
    """After minus before at the same interface, on explicitly identified sides."""
    _aligned(before, after)
    if (before.condition != after.condition or before.quantity == "potential_v" or not before.side
            or not after.side or before.side == after.side or before.source != after.source):
        raise ValueError("Specify two sides for the same vector field and processing stage")
    dv = _complete(after, before.quantity)-_complete(before, before.quantity)
    n = array64(normal)
    if n.shape not in ((3,), dv.shape) or not np.allclose(np.linalg.norm(n, axis=-1), 1., atol=1e-12, rtol=0.):
        raise ValueError("Use unit normals toward the second side")
    jump = np.sum(dv*n, axis=-1)
    return jump, dv-jump[..., None]*n


def lorentz_force_n(electric, magnetic, *, velocity_m_s, charge_c):
    """Reconstruct for one specified particle state. An absent interaction must be explicit."""
    v = array64(velocity_m_s)
    if electric is magnetic is None or v.shape[-1:] != (3,):
        raise ValueError("Supply a measured interaction and velocity vectors")
    if electric is not None and magnetic is not None:
        _aligned(electric, magnetic)
        if (electric.condition != magnetic.condition or electric.side != magnetic.side
                or electric.sample_key != magnetic.sample_key):
            raise ValueError("Align the electric and magnetic conditions")
    if v.shape != (electric if electric is not None else magnetic).positions_m.shape:
        raise ValueError("One velocity per position")
    e = _complete(electric, "electric_v_m") if electric is not None else 0.
    b = _complete(magnetic, "magnetic_t") if magnetic is not None else None
    return real64(charge_c)*lorentz_per_charge(e, v, b)
