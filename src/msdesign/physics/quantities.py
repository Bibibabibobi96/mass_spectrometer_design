"""Numerical boundaries for SI inputs. Units and physical ranges belong to the caller."""

from math import isfinite
from numbers import Integral, Real

import numpy as np


def real64(value) -> float:
    """Promote before doing arithmetic, including comparisons with clock edges."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("物理量须为实数，不接受布尔值或文本")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError("物理量超出 float64 范围") from error
    if not isfinite(result):
        raise ValueError("物理量须为有限值")
    return result


def integer(value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("须使用整数，不接受布尔值或浮点数")
    return int(value)


def boolean(value) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("开关或状态须为布尔值")
    return bool(value)


def vector(values, size: int) -> tuple[float, ...]:
    try:
        result = tuple(map(real64, values))
    except TypeError as error:
        raise ValueError(f"须指定 {size} 个分量") from error
    if len(result) != size:
        raise ValueError(f"须指定 {size} 个分量")
    return result


def _check_real(values):
    # NumPy promotes [True, 2] to integers before the dtype can be inspected.
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iuf":
            raise ValueError("物理量数组须为实数")
    elif isinstance(values, (list, tuple)):
        for value in values:
            _check_real(value)
    elif isinstance(values, bool) or not isinstance(values, Real):
        raise ValueError("物理量须为实数，不接受布尔值或文本")


def array64(values, *, allow_missing=False) -> np.ndarray:
    """Borrow for a calculation. Preserve missing samples only where explicitly supported."""
    _check_real(values)
    result = np.asarray(values, dtype=np.float64)
    invalid = np.isinf(result) if allow_missing else ~np.isfinite(result)
    if invalid.any():
        raise ValueError("物理量数组须为有限值")
    return result


def immutable(array: np.ndarray) -> np.ndarray:
    """Share immutable storage or detach from a caller-owned numeric buffer."""
    if array.dtype.kind not in "iuf":
        raise ValueError("仅支持实数或整数数组")
    base = array
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, bytes) and array.flags.c_contiguous:
        return array.view()
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
