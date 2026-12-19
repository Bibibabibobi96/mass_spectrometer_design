"""Short deterministic searches. The caller supplies science and the operation separately."""

from types import MappingProxyType
from typing import Mapping, NamedTuple

from ..analysis.search import Proposal
from ..analysis.selection import Assessment
from ..physics.quantities import integer, real64


class SearchResult(NamedTuple):
    measurements: Mapping[tuple, Assessment]
    pending: tuple | None
    reason: str


def iterate(suggest, *, use, limit, measure=None, history=()):
    """Replay ordered (point, assessment) pairs against a pure numerical proposal rule.

    limit counts total assessed points, including the prefix, never native starts.
    With no measure return the next suggestion without performing any new work.
    """
    limit = integer(limit)
    if use not in ("fit", "rank") or limit < 0:
        raise ValueError("须指定 fit 或 rank 及非负评价上限")
    previous = iter(history)
    end = object()
    rows, values = {}, {}
    samples = MappingProxyType(rows)

    def finish(pending, reason):
        if next(previous, end) is not end:
            raise ValueError("停止后仍有历史测量")
        return SearchResult(samples, pending, reason)

    while True:
        step = suggest(MappingProxyType(values))
        if not isinstance(step, Proposal):
            raise TypeError("选点只交付数值建议或停止依据")
        if step.point is None:
            return finish(None, step.reason)
        point = tuple(map(real64, step.point))
        if not point or point in rows:
            raise ValueError("候选为空或重复建议已测点")
        old = next(previous, end)
        if old is not end:
            key, row = old
            if tuple(map(real64, key)) != point:
                raise ValueError("历史提议顺序或实际条件不符")
        elif len(rows) >= limit:
            return finish(point, "budget_exhausted")
        elif measure is None:
            return finish(point, "suggested")
        else:
            row = measure(point)
        if not isinstance(row, Assessment):
            raise TypeError("需要对应工况下的科学评价")
        rows[point] = row
        allowed = row.fit if use == "fit" else row.eligible
        if not allowed or len(row.values) != 1 or row.values[0] is None or any(row.errors):
            return finish(None, "insufficient_feedback")
        values[point] = row.values[0]
