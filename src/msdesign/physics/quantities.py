"""Numerical boundaries for SI inputs. Units and physical ranges belong to the caller."""

from math import isfinite
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np


Channel = tuple[str, str]


def channel_key(key):
    if type(key) is not tuple or len(key) != 2 or any(type(s) is not str or not s.strip() for s in key):
        raise ValueError("Channel requires instance and local name")
    return key


class Axis(NamedTuple):
    """Physical coordinate, unit and optional instance or observation path."""
    quantity: str
    unit: str
    target: tuple[str, ...] = ()


def physical_axes(group):
    axes = tuple(group)
    if not axes or any(not isinstance(a, Axis) or not isinstance(a.target, tuple)
                       or not all(isinstance(s, str) and s.strip() for s in (a.quantity, a.unit, *a.target))
                       for a in axes):
        raise ValueError("Specify physical quantities, units and optional target paths")
    if len({(a.quantity, a.target) for a in axes}) != len(axes):
        raise ValueError("Repeating a physical axis in different units adds no independent direction")
    return axes


def real64(value) -> float:
    """Promote before doing arithmetic, including comparisons with clock edges."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Expected real quantity, no booleans or text")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("Quantity exceeds float64 range") from error
    if not isfinite(result):
        raise ValueError("Quantity must be finite")
    return result


def real_fields(obj, *names):
    """Normalize frozen design and instrument settings before any arithmetic."""
    for name in names:
        object.__setattr__(obj, name, real64(getattr(obj, name)))


def integer(value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Expected integer, no booleans or floats")
    return int(value)


def int64(value) -> int:
    value = integer(value)
    if not -(1 << 63) <= value < 1 << 63:
        raise ValueError("Integer exceeds signed 64-bit range")
    return value


def integers64(values) -> np.ndarray:
    """Exact signed column. Never pass identifiers, ticks or counts through a float."""
    if not isinstance(values, np.ndarray):
        values = np.fromiter(map(int64, values), dtype=np.int64)
    if values.ndim != 1 or values.dtype.kind not in "iu" or (
            values.dtype.kind == "u" and np.any(values > np.iinfo(np.int64).max)):
        raise ValueError("Expected a signed 64-bit integer column")
    return immutable(values.astype(np.int64, copy=False))


def boolean(value) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("Expected boolean flag")
    return bool(value)


def vector(values, size: int) -> tuple[float, ...]:
    try:
        result = tuple(map(real64, values))
    except TypeError as error:
        raise ValueError(f"Specify {size} components") from error
    if len(result) != size:
        raise ValueError(f"Specify {size} components")
    return result


def _check_real(values):
    # NumPy promotes [True, 2] to integers before the dtype can be inspected.
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iuf":
            raise ValueError("Expected real array")
    elif isinstance(values, (list, tuple)):
        for value in values:
            _check_real(value)
    elif isinstance(values, bool) or not isinstance(values, Real):
        raise ValueError("Expected real quantity, no booleans or text")


def array64(values, *, allow_missing=False) -> np.ndarray:
    """Borrow for a calculation. Preserve missing samples only where explicitly supported."""
    _check_real(values)
    result = np.asarray(values, dtype=np.float64)
    invalid = np.isinf(result) if allow_missing else ~np.isfinite(result)
    if invalid.any():
        raise ValueError("Array must be finite")
    return result


def column64(values, shape, *, allow_missing=False):
    """Freeze one column of scalars or vectors, including an empty population."""
    result = array64(values, allow_missing=allow_missing)
    if result.shape == (0,) and shape[0] == 0:
        result = result.reshape(shape)
    if result.shape != shape:
        raise ValueError(f"Expected numeric column of shape {shape}")
    return immutable(result)


def uniform_step(values, *, period=None):
    """Infer a signed grid step or check a positive clock period, including single-sample blocks."""
    x = array64(values)
    if x.ndim != 1 or x.size < (2 if period is None else 1):
        raise ValueError("Insufficient samples for a uniform grid")
    if period is None:
        step = real64((x[-1]-x[0])/(len(x)-1))
        rounding = 4*np.spacing(np.max(np.abs(x)))
    else:
        step = real64(period)
        rounding = 2*np.spacing(np.maximum(abs(x[1:]), abs(x[:-1])))
    error = abs(np.diff(x)-step)
    # Rounding cannot establish uniformity if adjacent slot assignments overlap.
    if (not step or period is not None and step < 0 or np.any(error > rounding)
            or np.any((error != 0) & (2*rounding >= abs(step)))):
        raise ValueError("Require resolved uniform spacing, use a closer origin if necessary")
    return step


def gap_exceeded(lower, upper, max_gap):
    """Compare a gap in one coordinate, allowing half the inward spacing of each endpoint."""
    limit = real64(max_gap)
    if limit <= 0:
        raise ValueError("Maximum sample gap must be positive")
    lower, upper = array64(lower), array64(upper)
    gap = upper-lower
    left = np.nextafter(lower, np.inf)-lower
    right = upper-np.nextafter(upper, -np.inf)
    return (gap > limit) & ((gap-limit > .5*(left+right)) | (np.maximum(left, right) > limit))


def circle_direction(angle_rad):
    """Keep exact represented quadrant angles on their coordinate axes, including joins."""
    angle = array64(angle_rad)
    quarter = np.pi/2
    axis = np.rint(angle/quarter)
    on_axis = (angle == axis*quarter) & (abs(axis) < 2**52)
    return np.stack((np.where(on_axis & (axis % 2 == 1), 0., np.cos(angle)),
                     np.where(on_axis & (axis % 2 == 0), 0., np.sin(angle))), axis=-1)


def paired_direction(pair_count, site, angle_rad):
    """Uniform circle sites with exact antipodes, counted from the given orientation."""
    n, i = integer(pair_count), integer(site)
    if not 0 <= i < 2*n:
        raise ValueError("Site outside the array")
    return circle_direction(real64(angle_rad)+(i % n)*np.pi/n) * (1 if i < n else -1)


def immutable(array: np.ndarray) -> np.ndarray:
    """Share immutable storage or detach from a caller-owned numeric buffer."""
    if array.dtype.kind not in "iuf":
        raise ValueError("Expected real or integer array")
    base = array
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, bytes) and array.flags.c_contiguous:
        return array.view()
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
