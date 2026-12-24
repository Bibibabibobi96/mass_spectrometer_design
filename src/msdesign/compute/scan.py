"""Finite, independent trials. Only the caller knows which conditions are fixed."""

from collections.abc import Sized
from concurrent.futures import CancelledError
from dataclasses import dataclass
from functools import partial
from itertools import chain, islice, product
from threading import Condition, get_ident
from time import perf_counter
from typing import NamedTuple

import numpy as np

from ..physics.quantities import boolean, integer, real64, vector


def levels(start, stop, count, *, spacing):
    """Include both endpoints. For a single specified value use a one-element tuple."""
    a, b, n = real64(start), real64(stop), integer(count)
    if n < 2 or spacing not in ("linear", "log") or spacing == "log" and min(a, b) <= 0:
        raise ValueError("Specify at least two points and linear or positive log spacing")
    return tuple(map(real64, (np.linspace if spacing == "linear" else np.geomspace)(a, b, n)))


def combinations(*axes, mode):
    """Check all paired lengths before any measurement. Never expand the product in memory."""
    if not axes or mode not in ("paired", "product"):
        raise ValueError("Specify scan axes and paired or product")
    axes = tuple(tuple(a) for a in axes)
    if mode == "product":
        return product(*axes)
    if len(set(map(len, axes))) != 1:
        raise ValueError("Paired scan axis lengths differ")
    return zip(*axes, strict=True)


def stratified(bounds, count, *, seed):
    """Latin hypercube, one draw per stratum per axis. Preserve the joint row order."""
    from scipy.stats import qmc

    intervals = tuple(vector(pair, 2) for pair in bounds)
    n, seed = integer(count), integer(seed)
    if not intervals or n < 1 or seed < 0 or any(a >= b for a, b in intervals):
        raise ValueError("Stratification requires increasing interval, positive count and nonnegative seed")
    sample = qmc.LatinHypercube(len(intervals), seed=seed).random(n)
    return map(tuple, qmc.scale(sample, *zip(*intervals)))


class Sample(NamedTuple):
    position: int
    requested: object
    effective: object
    result: object
    reused_from: int | None
    wall_s: float
    wait_s: float
    elapsed_s: float
    recovered: bool = False


class Progress(NamedTuple):
    requested: int
    completed: int
    reused: int
    measurements: int
    fresh: int
    waiting: int
    failed: int
    cancelled: int
    first_result_s: float | None
    elapsed_s: float


@dataclass(slots=True)
class _Work:
    position: int
    owner: int | None
    value: object = None
    failure: BaseException | None = None


class Evaluations:
    """One fixed method, output contract and baseline. No scheduler or global cache.

    Callers may join an outstanding measurement. Only the original caller runs
    it. Never pass an unrestricted native launcher to concurrent callers.
    """

    def __init__(self, measure, *, resolve=None, reuse=True, start=0):
        self._measure, self._resolve = measure, resolve
        self._start, self._reuse = integer(start), boolean(reuse)
        if self._start < 0:
            raise ValueError("Negative scan start")
        self._lock, self._shared = Condition(), {}
        self._count = self._completed = self._reused = self._waiting = 0
        self._failed = self._cancelled = self._measurements = self._fresh = 0
        self._first = None
        self._begin = self._last = perf_counter()

    def progress(self):
        """Time to the last delivery while idle. An unknown total stays unknown."""
        with self._lock:
            active = self._count - self._completed - self._failed - self._cancelled
            end = perf_counter() if active else self._last
            return Progress(self._count, self._completed, self._reused,
                            self._measurements, self._fresh, self._waiting,
                            self._failed, self._cancelled, self._first, end - self._begin)

    def _cancel(self):
        self._cancelled += 1
        self._last = perf_counter()
        raise CancelledError

    def _join(self, work, cancel):
        if work.owner == get_ident():
            self._failed += 1
            raise RuntimeError("A measurement cannot wait on itself")
        waited = 0.
        if work.owner is not None:
            start = perf_counter()
            self._waiting += 1
            try:
                while work.owner is not None:
                    if cancel is not None and cancel.is_set():
                        self._cancel()
                    self._lock.wait(None if cancel is None else .05)
                waited = perf_counter() - start
            finally:
                self._waiting -= 1
        if work.failure is not None:
            self._failed += 1
            self._last = perf_counter()
            raise RuntimeError("Shared measurement failed") from work.failure
        return waited

    def evaluate(self, request, *, fresh=False, cancel=None):
        """Withdraw interest without interrupting the producer or changing its result."""
        begin = perf_counter()
        fresh = boolean(fresh)
        if cancel is not None and cancel.is_set():
            with self._lock:
                self._count += 1
                self._cancel()
        effective = request if self._resolve is None else self._resolve(request)
        wall = waited = 0.
        with self._lock:
            i = self._start + self._count
            work = _Work(i, get_ident())
            if cancel is not None and cancel.is_set():
                self._count += 1
                self._cancel()
            if self._reuse and not fresh:
                work = self._shared.setdefault((type(effective), effective), work)
            self._count += 1
            if work.position != i:
                waited = self._join(work, cancel)
            else:
                self._measurements += 1
                self._fresh += fresh
        if work.position == i:
            start = perf_counter()
            try:
                work.value = self._measure(effective, fresh=fresh)
                wall = perf_counter() - start
            except BaseException as exc:
                work.failure = exc
                raise
            finally:
                with self._lock:
                    work.owner = None
                    if work.failure is not None:
                        self._failed += 1
                        self._last = perf_counter()
                    if self._waiting:
                        self._lock.notify_all()
        with self._lock:
            if cancel is not None and cancel.is_set():
                self._cancel()
            self._last = perf_counter()
            if self._first is None:
                self._first = self._last - self._begin
            self._completed += 1
            self._reused += work.position != i
            return Sample(i, request, effective, work.value, None if work.position == i else work.position,
                          wall, waited, self._last - begin)


def _measure(measure, item):
    effective, fresh = item
    return measure(effective, fresh=fresh)


def _independent(requests, measure, resolve, fresh_at, reuse, start, dispatch, ordered, window):
    """Register in request order. Limit unfinished positions even for an all-duplicate stream."""
    worker = partial(_measure, measure)
    owners, results_by_owner = {}, {}
    positions = enumerate(requests, start)
    failure = None
    while True:
        groups, results, jobs = {}, {}, []
        for i, request in islice(positions, window):
            begin = perf_counter()
            effective = request if resolve is None else resolve(request)
            fresh = i in fresh_at
            owner = i
            if reuse and not fresh:
                owner = owners.setdefault((type(effective), effective), i)
            if owner == i:
                jobs.append((i, (effective, fresh)))
            groups.setdefault(owner, []).append((i, request, effective, begin))
        if not groups:
            if failure is not None:
                raise failure
            return
        first = next(iter(groups.values()))[0][0]
        missing = set(groups)
        for done in chain((results_by_owner[k] for k in groups if k in results_by_owner),
                          dispatch(worker, jobs, count=len(jobs)) if jobs else ()):
            owner = done.key
            missing.remove(owner)
            if reuse and owner not in fresh_at:
                results_by_owner[owner] = done
            if done.error is not None:
                if failure is None:
                    failure = done.error
                continue
            for i, request, effective, begin in groups[owner]:
                elapsed = perf_counter() - begin
                sample = Sample(i, request, effective, done.value, None if i == owner else owner,
                                done.wall_s if i == owner else 0.,
                                elapsed if i != owner and owner >= first else 0., elapsed, done.recovered)
                if ordered:
                    results[i] = sample
                else:
                    yield sample
        if ordered:
            for i in sorted(results):
                yield results[i]
        if missing:
            if failure is not None:
                raise failure
            raise CancelledError("Independent scan stopped before full coverage")


def scan(requests, measure, *, resolve=None, fresh_at=(), reuse=True, start=0,
         dispatch=None, ordered=True, window=256):
    """Yield every position. measure(effective, fresh=...) owns the actual operation.

    resolve maps a request to immutable, hashable inputs within this fixed context.
    Results must be safe to share. Disable local retention for large unique streams.
    A fresh trial bypasses reuse without replacing the original observation.
    """
    start = integer(start)
    if start < 0:
        raise ValueError("Negative scan start")
    fresh_at = frozenset(map(integer, fresh_at))
    if fresh_at:
        count = max(fresh_at) - start + 1
        if min(fresh_at) < start:
            raise ValueError("Independent repeat outside current scan range")
        if isinstance(requests, Sized):
            available = len(requests)
        else:
            tail = iter(requests)
            prefix = tuple(islice(tail, count))
            requests = chain(prefix, tail)
            available = len(prefix)
        if count > available:
            raise ValueError("Independent repeat outside current scan range")
    if dispatch is not None:
        if integer(window) < 1:
            raise ValueError("Positive request window required")
        yield from _independent(requests, measure, resolve, fresh_at, boolean(reuse), start,
                                dispatch, boolean(ordered), window)
        return
    batch = Evaluations(measure, resolve=resolve, reuse=reuse, start=start)
    for i, requested in enumerate(requests, start=start):
        yield batch.evaluate(requested, fresh=i in fresh_at)
