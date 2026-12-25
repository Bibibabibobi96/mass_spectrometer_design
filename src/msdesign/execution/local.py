"""Bounded, single-owner execution of independent local calls. No native submission."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context, parent_process
import os
import pickle
from threading import Condition
from time import perf_counter
from typing import NamedTuple

from .ownership import claim_dispatch
from .resources import Resources, capacity, local_budget
from .space import Space, SpaceError


def _pack(value):
    """Keep array mutability across our own process pipe, even with protocol 4 transport."""
    buffers = []

    def separate(buffer):
        view = buffer.raw()
        buffers.append(bytes(view) if view.readonly else bytearray(view))

    return pickle.dumps(value, protocol=5, buffer_callback=separate), buffers


def _unpack(message):
    return pickle.loads(message[0], buffers=message[1])


def _credit(sizes, peak, slots):
    # We cannot choose which worker takes the next call. Count only guaranteed reuse.
    reusable = sum(min(size, peak) for size in sorted(sizes)[:slots])
    return reusable, sum(sizes) - reusable


def _start(method, threads, prepare, pids):
    # Only child processes set library limits. Leave the caller's libraries alone.
    global _call
    from threadpoolctl import threadpool_info, threadpool_limits
    with pids.get_lock():
        pids[pids[:].index(0)] = os.getpid()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(threads)
    threadpool_limits(limits=threads)
    method = _unpack(method)
    _call = method() if prepare else method
    threadpool_limits(limits=threads)
    if any((p["num_threads"] or 0) > threads for p in threadpool_info()):
        raise RuntimeError("Worker library threads exceed local budget")


def _perform(item):
    item = _unpack(item)
    start = perf_counter()
    value = _call(item)
    elapsed = perf_counter() - start
    return _pack(value), elapsed


class Completion(NamedTuple):
    key: int
    value: object
    wall_s: float
    error: Exception | None = None
    recovered: bool = False

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value


class Activity(NamedTuple):
    state: str
    submitted: int
    outstanding: int
    completed: int
    recovered: int
    failed: int
    unknown: int
    limiting: tuple[str, ...]


class Local:
    """Use one scope per study. Only pass the bound run operation to computation."""

    def __init__(self, *, each=None, verified=1, workers=None, maximum=None, probe=False,
                 budget=None, available=local_budget, space=None, storage=None, timing=None, journal=None, verify=None):
        if (type(probe) is not bool or type(verified) is not int or
                any(type(n) is not int or n < 1 for n in (verified, workers, maximum) if n is not None)):
            raise ValueError("Positive worker counts required")
        if workers is not None and (workers > verified and not probe or maximum and workers > maximum):
            raise ValueError("Exact worker count exceeds verified or requested limit")
        self.limit = workers or min(verified, maximum or verified)
        if (workers or self.limit > 1 or budget is not None or each is not None) and (not each or not each.cores):
            raise ValueError("Specify the full per-worker resource cost")
        self.each, self.exact, self.budget = each, workers, budget
        self.available, self.space = available, dict(space or {})
        self.storage = storage or Space()
        self._writes = {}
        self.timing, self.journal, self.verify = timing, journal, verify
        self._lock = Condition()
        self._pause = self._stop = self._busy = False
        self._open = None
        self._pool = self._bound = None
        self._pending = {}
        self._active = self._sent = self._done = self._reused = self._failed = self._unknown = 0
        self._limiting = ()

    def __enter__(self):
        if self._open is not None:
            raise RuntimeError("Local scope already used")
        self._open = True
        return self

    def __exit__(self, *exc):
        self._open = False
        try:
            if self._busy:
                self.stop()
                self._drain()
        finally:
            self._release()

    def _release(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = self._bound = None

    def pause(self):
        with self._lock:
            self._pause = True

    def resume(self):
        with self._lock:
            self._pause = False
            self._lock.notify_all()

    def stop(self):
        with self._lock:
            self._stop = True
            self._lock.notify_all()

    def progress(self):
        with self._lock:
            state = (("stopping" if self._active else "stopped") if self._stop else
                     "closed" if self._open is False else ("pausing" if self._active else "paused") if self._pause else
                     "running" if self._busy else "idle")
            return Activity(state, self._sent, self._active, self._done, self._reused,
                            self._failed, self._unknown, self._limiting)

    def _room(self, n, running):
        r = self.each
        resident, committed = [], []
        if self._pool is not None:
            import psutil
            for pid in self._pids.get_obj():
                try:
                    mem = psutil.Process(pid).memory_info() if pid else None
                except psutil.Error:
                    mem = None
                resident.append(getattr(mem, "rss", 0))
                committed.append(getattr(mem, "private", 0))
        rss, other_rss = _credit(resident, r.memory_bytes, running+1)
        private, other_commit = _credit(committed, r.commit_bytes, running+1)
        current = self.available()
        free = Resources(current.cores, None if current.memory_bytes is None else current.memory_bytes + rss,
                         None if current.commit_bytes is None else current.commit_bytes + private)
        active = Resources(r.cores * running, other_rss, other_commit)
        pending = Resources(0, (r.memory_bytes or 0)*running, (r.commit_bytes or 0)*running)
        volumes = self.storage.preview(self.space) if self.space else ()
        room = capacity(n-running, available=free, each=r, verified=n, running=running,
                        active=active, pending=pending, budget=self.budget, volumes=volumes)
        self._limiting = room.limiting
        return room.additional

    def _width(self, method, prepare, count):
        if self.each is None:
            return 0  # Direct calls do not create a pool or change the caller's thread limits.
        n = self.limit
        if self.exact is None and count is not None:
            n = self.timing.workers(count, n) if self.timing else max(1, min(count, n))
        if self._bound is not None:
            current, factory, size = self._bound
            if method is not current or prepare != factory or n > size:
                self._release()
        return n

    def _admit_width(self, n):
        if not n:
            return 0
        room = self._room(n, len(self._pending))
        if not room or self.exact and room < n-len(self._pending):
            return None
        if self._pool is not None:
            return n
        # Resolve optional dependencies before registering any attempted work.
        import psutil
        import threadpoolctl
        if tuple(map(int, threadpoolctl.__version__.split(".")[:2])) < (3, 6):
            raise RuntimeError("Use threadpoolctl >= 3.6 to detect SciPy OpenBLAS workers")
        return min(n, room)

    def _accept(self, key, item, n, lookup):
        options = dict(needs_check=self.verify is not None)
        if lookup:
            saved = self.journal.claim(key, item, reuse_only=True, **options)
            if saved is not None:
                return None, saved
        width = self._admit_width(n)
        if width is None:
            return None, None
        if self.space:
            if key in self._writes:
                raise ValueError("Duplicate active writer")
            try:
                self._writes[key] = self.storage._claim(self.space)
            except SpaceError:
                self._limiting = ("disk",)
                if not self._pending or self.exact:
                    raise
                return None, None
        try:
            saved = self.journal.claim(key, item, **options) if self.journal else None
        except BaseException:
            self.storage._end(self._writes.pop(key, None), unused=True)
            raise
        if saved is not None:
            self.storage._end(self._writes.pop(key, None), unused=True)
        return width, saved

    def _take(self):
        future = next(iter(wait(self._pending, return_when=FIRST_COMPLETED).done))
        return self._collect(future, self._pending.pop(future))

    def _submit(self, method, prepare, n, item):
        if self._pool is None:
            context = get_context("spawn")
            self._pids = context.Array("i", n)
            self._pool = ProcessPoolExecutor(n, mp_context=context, initializer=_start,
                initargs=(_pack(method), self.each.cores, prepare, self._pids))
            self._bound = method, prepare, n
        return self._pool.submit(_perform, _pack(item))

    def run(self, method, items, *, prepare=False, count=None):
        """Stream (key, input) pairs. prepare calls a zero-argument factory once per worker."""
        with self._lock:
            if not self._open or self._busy or self._stop or parent_process() is not None:
                raise RuntimeError("One active owner per open local scope, no nested dispatch")
            self._busy = claim_dispatch()
        try:
            n, call = self._width(method, prepare, count), None
            for key, item in items:
                lookup = self.journal is not None and bool(n or self.space)
                while True:
                    with self._lock:
                        while self._pause and not self._stop and not self._pending:
                            self._lock.wait()
                        stopped = self._stop
                        if stopped:
                            break
                        if not self._pause and (not n or len(self._pending) < n):
                            width, old = self._accept(key, item, n, lookup)
                            lookup = False  # Waiting for capacity cannot invalidate the conditional insert.
                            if old is not None:
                                break
                            if width is not None:
                                n = width
                                self._sent += 1
                                self._active += 1
                                break
                    if not self._pending:
                        raise RuntimeError(f"No additional capacity: {self._limiting}")
                    yield self._take()
                if stopped:
                    break
                if old is not None:
                    status, value = old
                    self._check(key, value, status == "produced")
                    self._reused += 1
                    yield Completion(key, value, 0., recovered=True)
                elif n:
                    try:
                        self._pending[self._submit(method, prepare, n, item)] = key
                    except BaseException as error:
                        yield self._failure(key, error, unknown=True)
                else:
                    start = perf_counter()
                    try:
                        if call is None:
                            call = method() if prepare else method
                        value = call(item)
                    except BaseException as error:
                        yield self._failure(key, error, perf_counter()-start)
                    else:
                        yield self._finish(Completion(key, value, perf_counter()-start))
                if self._stop:
                    break
            while self._pending:
                yield self._take()
        finally:
            self._drain()

    def _drain(self):
        error = None
        try:
            while self._pending:
                # No more streaming. Account for every submitted position even if several were interrupted.
                try:
                    self._collect(*self._pending.popitem())
                except BaseException as exc:
                    error = error or exc
            if self._writes:
                # A broken pool cannot confirm results. Join its writers before settling their peaks.
                self._release()
                for token in self._writes.values():
                    self.storage._end(token)
                self._writes.clear()
            if error is not None:
                raise error
        finally:
            if self._busy:
                self._busy.release()
                self._busy = False

    def _collect(self, future, key):
        try:
            message, seconds = future.result()
            value = _unpack(message)
        except BaseException as error:
            return self._failure(key, error, unknown=isinstance(error, BrokenProcessPool))
        return self._finish(Completion(key, value, seconds))

    def _failure(self, key, error, elapsed=0., *, unknown=False):
        interrupted = not isinstance(error, Exception)
        if interrupted or unknown:
            self.stop()
        row = self._finish(Completion(key, None, elapsed, error), unknown=interrupted or unknown)
        if interrupted:
            raise error
        return row

    def _check(self, key, value, produced):
        if self.verify is not None:
            self.verify(key, value)
        if produced:
            self.journal.confirm(key, value)

    def _finish(self, row, *, unknown=False):
        stopped = not unknown
        try:
            if row.error is None:
                check = self.verify is not None and self.journal is not None
                if self.journal is not None:
                    value = self.journal.complete(row.key, row.value)
                    row = row._replace(value=value)
                self._check(row.key, row.value, check)
            elif self.journal is not None:
                self.journal.fail(row.key, row.error, unknown=unknown)
        except Exception as error:
            self.stop()
            row, unknown = row._replace(value=None, error=error), True
        finally:
            if stopped:
                self.storage._end(self._writes.pop(row.key, None))
        with self._lock:
            self._active -= 1
            self._unknown += unknown
            self._failed += row.error is not None and not unknown
            self._done += row.error is None
        return row
