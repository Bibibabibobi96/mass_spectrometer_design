"""Finite, independent trials. Only the caller knows which conditions are fixed."""

from collections.abc import Sized
from itertools import chain, islice, product
from time import perf_counter
from typing import NamedTuple

import numpy as np

from ..physics.quantities import boolean, integer, real64, vector


def levels(start, stop, count, *, spacing):
    """Include both endpoints. For a single specified value use a one-element tuple."""
    a, b, n = real64(start), real64(stop), integer(count)
    if n < 2 or spacing not in ("linear", "log") or spacing == "log" and min(a, b) <= 0:
        raise ValueError("须指定至少两点及 linear 或正值 log 间隔")
    return tuple(map(real64, (np.linspace if spacing == "linear" else np.geomspace)(a, b, n)))


def combinations(*axes, mode):
    """Check all paired lengths before any measurement. Never expand the product in memory."""
    if not axes or mode not in ("paired", "product"):
        raise ValueError("须给出扫描轴并明确 paired 或 product")
    axes = tuple(tuple(a) for a in axes)
    if mode == "product":
        return product(*axes)
    if len(set(map(len, axes))) != 1:
        raise ValueError("配对扫描各轴长度不一致")
    return zip(*axes, strict=True)


def stratified(bounds, count, *, seed):
    """Latin hypercube, one draw per stratum per axis. Preserve the joint row order."""
    from scipy.stats import qmc

    intervals = tuple(vector(pair, 2) for pair in bounds)
    n, seed = integer(count), integer(seed)
    if not intervals or n < 1 or seed < 0 or any(a >= b for a, b in intervals):
        raise ValueError("分层抽样须给出递增区间、正样本数和非负种子")
    sample = qmc.LatinHypercube(len(intervals), seed=seed).random(n)
    return map(tuple, qmc.scale(sample, *zip(*intervals)))


class Sample(NamedTuple):
    position: int
    requested: object
    effective: object
    result: object
    reused_from: int | None
    wall_s: float


def scan(requests, measure, *, resolve=None, fresh_at=(), reuse=True, start=0):
    """Yield every position. measure(effective, fresh=...) owns the actual operation.

    resolve maps a request to immutable, hashable inputs within this fixed context.
    Results must be safe to share. Disable local retention for large unique streams.
    A fresh trial bypasses reuse without replacing the original observation.
    """
    start = integer(start)
    if start < 0:
        raise ValueError("扫描起始位置须非负")
    fresh_at = frozenset(map(integer, fresh_at))
    if fresh_at:
        count = max(fresh_at) - start + 1
        if min(fresh_at) < start:
            raise ValueError("独立复算位置须在本段扫描范围内")
        if isinstance(requests, Sized):
            available = len(requests)
        else:
            tail = iter(requests)
            prefix = tuple(islice(tail, count))
            requests = chain(prefix, tail)
            available = len(prefix)
        if count > available:
            raise ValueError("独立复算位置须在本段扫描范围内")
    reuse = boolean(reuse)
    seen = {}
    for i, requested in enumerate(requests, start=start):
        effective = requested if resolve is None else resolve(requested)
        fresh = i in fresh_at
        key = type(effective), effective
        if reuse and not fresh and key in seen:
            first, value = seen[key]
            yield Sample(i, requested, effective, value, first, 0.)
            continue
        started = perf_counter()
        value = measure(effective, fresh=fresh)
        elapsed = perf_counter() - started
        if reuse and not fresh:
            seen[key] = i, value
        yield Sample(i, requested, effective, value, None, elapsed)
