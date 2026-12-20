"""Compare existing estimates for one stated purpose. All indices refer to input rows."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..physics.quantities import boolean, real64, vector


def meets_limit(value, *, direction, limit, error):
    """Inclusive minimum/maximum, with an established absolute error bound."""
    x, limit, error = map(real64, (value, limit, error))
    if direction not in ("min", "max") or error < 0:
        raise ValueError("Specify min or max with nonnegative error bound")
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
            raise ValueError("Unknown observation basis")
        values = tuple(None if x is None else real64(x) for x in self.values)
        tests = tuple(None if x is None else boolean(x) for x in self.requirements)
        fit = boolean(self.fit)
        errors = tuple(map(real64, self.errors))
        if errors and (len(errors) != len(values) or min(errors) < 0):
            raise ValueError("Each objective requires a nonnegative absolute error bound")
        if not isinstance(self.reason, str) or self.evidence != "measured" and (fit or not self.reason.strip()):
            raise ValueError("Insufficient evidence requires a reason and precludes fitting")
        if fit and (not values or None in values):
            raise ValueError("All fit quantities must be available")
        if self.evidence in ("invalid_design", "failed") and values:
            raise ValueError("Cannot set objectives without measurements")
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
        raise ValueError("Specify min or max per objective")
    if mode not in ("single", "priority", "weighted", "pareto") or mode == "single" and n != 1:
        raise ValueError("Selection method incompatible with objective count")
    signs = np.array([1. if d == "max" else -1. for d in directions])
    if mode == "weighted":
        w, s = vector(weights, n), vector(scales, n)
        if min(w) < 0 or not any(w) or min(s) <= 0:
            raise ValueError("Specify nonnegative weights with positive sum and positive scales")
        factors = np.divide(w, s)
    elif weights is not None or scales is not None:
        raise ValueError("Only weighted selection accepts weights and scales")

    groups = {True: [], False: [], None: []}
    for i, row in enumerate(rows):
        if row.values and len(row.values) != n:
            raise ValueError("Objective count mismatch")
        groups[row.eligible].append(i)
    active = groups[True]
    if len({len(r.requirements) for r in rows if r.evidence == "measured"}) > 1:
        raise ValueError("Use identical required constraints with None for missing values")
    if len({bool(rows[i].errors) for i in active}) > 1:
        raise ValueError("Cannot mix bounded and unsupported objective errors")
    fit = tuple(i for i, row in enumerate(rows) if row.fit)
    selected = []
    if active:
        values = signs * np.array([rows[i].values for i in active])
        errors = np.array([rows[i].errors or (0.,)*n for i in active])
        if mode == "weighted":
            values, errors = (values @ factors)[:, None], (errors @ factors)[:, None]
        lo, hi = values - errors, values + errors
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("Objective conversion or interval overflow")
        if lo.shape[1] == 1 or mode == "priority":
            best_lower = max(map(tuple, lo))
            selected = [i for i, upper in zip(active, hi, strict=True) if tuple(upper) >= best_lower]
        else:
            for i, upper in enumerate(hi):
                dominated = np.any(np.all(lo >= upper, axis=1) & np.any(lo > upper, axis=1))
                if not dominated:
                    selected.append(active[i])
    return Selection(tuple(selected), tuple(groups[False]), tuple(groups[None]), fit)
