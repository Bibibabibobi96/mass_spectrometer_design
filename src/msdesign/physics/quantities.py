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


def integer(value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Expected integer, no booleans or floats")
    return int(value)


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


def gap_exceeded(left_s, right_s, max_gap_s):
    """Compare durations only. Charge each endpoint half its spacing towards the other."""
    limit = real64(max_gap_s)
    if limit <= 0:
        raise ValueError("Maximum sample gap must be positive")
    left_s, right_s = array64(left_s), array64(right_s)
    dt = right_s-left_s
    left = np.nextafter(left_s, np.inf)-left_s
    right = right_s-np.nextafter(right_s, -np.inf)
    return (dt > limit) & ((dt-limit > .5*(left+right)) | (np.maximum(left, right) > limit))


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
