"""Compare existing estimates for one stated purpose. All indices refer to input rows."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..physics.quantities import boolean, real64, vector


def meets_limit(value, *, direction, limit, error):
    """Inclusive minimum/maximum, with an established absolute error bound."""
    x, limit, error = map(real64, (value, limit, error))
    if direction not in ("min", "max") or error < 0:
        raise ValueError("须指定下限 min 或上限 max 及非负误差界")
    margin = x - limit if direction == "min" else limit - x
    return True if margin >= error else False if margin < -error else None


@dataclass(frozen=True)
class Assessment:
    """One purpose per assessment. None denotes an undecided test or undefined objective."""
    evidence: str
    values: tuple = ()
    requirements: tuple = ()
    fit: bool = False
    errors: tuple = ()
    reason: str = ""

    def __post_init__(self):
        if self.evidence not in ("measured", "invalid_design", "failed", "incomplete", "unverified"):
            raise ValueError("未知的观测依据")
        values = tuple(None if x is None else real64(x) for x in self.values)
        tests = tuple(None if x is None else boolean(x) for x in self.requirements)
        fit = boolean(self.fit)
        errors = tuple(map(real64, self.errors))
        if errors and (len(errors) != len(values) or min(errors) < 0):
            raise ValueError("每个目标须有对应的非负绝对误差界")
        if not isinstance(self.reason, str) or self.evidence != "measured" and (fit or not self.reason.strip()):
            raise ValueError("证据不足须说明原因且不能用于拟合")
        if fit and (not values or None in values):
            raise ValueError("拟合量须全部可用")
        if self.evidence in ("invalid_design", "failed") and values:
            raise ValueError("没有测量时不能填写目标值")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "requirements", tests)
        object.__setattr__(self, "fit", fit)
        object.__setattr__(self, "errors", errors)

    @property
    def eligible(self):
        if self.evidence == "invalid_design":
            return False
        if self.evidence != "measured":
            return None
        if False in self.requirements:
            return False
        if None in self.requirements or not self.values or None in self.values:
            return None
        return True


class Selection(NamedTuple):
    front: tuple[int, ...]
    rejected: tuple[int, ...]
    pending: tuple[int, ...]
    fit: tuple[int, ...]


def select(rows, *, directions, mode, weights=None, scales=None):
    """Keep ties and unresolved alternatives. Only proven dominance eliminates a row.

    directions order also specifies priority in lexicographic mode. An omitted error
    vector compares the reported numbers only, without any inference about accuracy.
    """
    rows, directions = tuple(rows), tuple(directions)
    n = len(directions)
    if not n or any(d not in ("min", "max") for d in directions):
        raise ValueError("逐项目标指定 min 或 max")
    if mode not in ("single", "priority", "weighted", "pareto") or mode == "single" and n != 1:
        raise ValueError("选择方式和目标数量不符")
    signs = np.array([1. if d == "max" else -1. for d in directions])
    if mode == "weighted":
        w, s = vector(weights, n), vector(scales, n)
        if min(w) < 0 or not any(w) or min(s) <= 0:
            raise ValueError("须明确非负且不全零的权重和各目标正尺度")
        factors = np.divide(w, s)
    elif weights is not None or scales is not None:
        raise ValueError("仅加权选择接受权重和尺度")

    groups = {True: [], False: [], None: []}
    for i, row in enumerate(rows):
        if row.values and len(row.values) != n:
            raise ValueError("目标数量不符")
        groups[row.eligible].append(i)
    active = groups[True]
    if len({len(r.requirements) for r in rows if r.evidence == "measured"}) > 1:
        raise ValueError("各项测量须使用相同的强制条件，缺项标记为 None")
    if len({bool(rows[i].errors) for i in active}) > 1:
        raise ValueError("同次比较不能混用有误差界和无误差依据的目标")
    fit = tuple(i for i, row in enumerate(rows) if row.fit)
    selected = []
    if active:
        values = signs * np.array([rows[i].values for i in active])
        errors = np.array([rows[i].errors or (0.,)*n for i in active])
        if mode == "weighted":
            values, errors = (values @ factors)[:, None], (errors @ factors)[:, None]
        lo, hi = values - errors, values + errors
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("目标换算或误差区间超出数值范围")
        if lo.shape[1] == 1 or mode == "priority":
            best_lower = max(map(tuple, lo))
            selected = [i for i, upper in zip(active, hi, strict=True) if tuple(upper) >= best_lower]
        else:
            for i, upper in enumerate(hi):
                dominated = np.any(np.all(lo >= upper, axis=1) & np.any(lo > upper, axis=1))
                if not dominated:
                    selected.append(active[i])
    return Selection(tuple(selected), tuple(groups[False]), tuple(groups[None]), fit)
