"""One native owner. Only waiting and measurement may leave the dispatch thread."""
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite
from multiprocessing import parent_process
from pathlib import Path
import shutil
import subprocess
from threading import Condition
from time import perf_counter
from typing import NamedTuple

from ..invocations.operation import KINDS, Evidence, Files, Operation, Submission
from ..store.assets import Inputs, asset, publish, seal, staging_directory
from ..store.index import attempt, attempt_costs, decode, encode, initialize, reserve, update_attempt
from .monitoring import observed_wait
from .ownership import check_idle, claim_dispatch, drain, launch, workstation
from .resources import Resources, capacity, local_budget


class NativeCost(NamedTuple):
    attempts: int
    fly_starts: int
    solve_starts: int
    fly_charged: int
    solve_charged: int
    unresolved: tuple[str, ...]
    process_s: float | None
    prepare_s: float | None
    collect_s: float | None
    publish_s: float | None


def native_cost(root, idents):
    """Known starts and cumulative process time, independent of position count."""
    starts = {"fly": 0, "solve": 0}
    charges = starts.copy()
    pending = []
    timings = dict.fromkeys(("process_s", "prepare_s", "collect_s", "publish_s"), 0.)
    count = 0
    for row in attempt_costs(root, idents):
        count += 1
        if row["status"] == "not_started":
            continue
        meter = row["charged_kind"] or row["kind"]
        if row["status"] in ("reserved", "running", "unknown") or row["starts"] is None:
            pending.append(row["id"])
        if meter in starts:
            charges[meter] += row["charge"]
            if row["starts"] is not None:
                starts[meter] += row["starts"]
        for name, total in timings.items():
            timings[name] = None if total is None or row[name] is None else total + row[name]
    return NativeCost(count, starts["fly"], starts["solve"], charges["fly"], charges["solve"],
                      tuple(pending), **timings)


@dataclass(frozen=True)
class NativeJob:
    operation: Operation
    memory_bytes: int
    commit_bytes: int
    space: dict | None = None
    upstream: str | None = None
    candidate: object = None
    fresh: bool = False
    retry_of: str | None = None

    def __post_init__(self):
        if type(self.operation) is not Operation:
            raise TypeError("Specify a complete native request")
        _check_repeat(self.fresh, self.retry_of)

    @property
    def resources(self):
        return Resources(self.operation.cores, self.memory_bytes, self.commit_bytes)


class _Running(NamedTuple):
    job: NativeJob
    ident: str
    proc: subprocess.Popen
    group: object
    start: float
    usage: dict


class NativeProgress(NamedTuple):
    state: str
    active: tuple
    reservations: tuple[str, ...]
    limiting: tuple[str, ...]


def _check_repeat(fresh, retry_of):
    if type(fresh) is not bool:
        raise ValueError("Specify an independent repeat explicitly")
    if retry_of is not None and (fresh or type(retry_of) is not str or not retry_of.strip()):
        raise ValueError("An explicit retry requires a trial ID and excludes independent repeat")


def _admit(kind, *, busy, failed, retry_of, grant, spent):
    if busy:
        raise RuntimeError("Check native evidence for pending trials")
    if failed != retry_of:
        raise RuntimeError("Review failed trials and name the latest matching trial for explicit retry")
    if kind not in ("fly", "solve"):
        return 0
    if grant is None:
        raise PermissionError("No native allowance at this work root")
    if grant[kind] is not None and spent >= grant[kind]:
        raise RuntimeError(f"{kind} budget exhausted")
    return 1


def _outcome(op, work, code):
    proof = op.observe(work, code)
    if not isinstance(proof, Evidence):
        raise TypeError("Missing native receipt")
    expected = op.kind if op.kind in ("solve", "fly") else None
    meter = proof.meter or expected
    count = proof.starts if proof.meter or not expected else None
    if count is None or count > 1 or meter != expected:
        state = "unknown"
    elif code or not proof.complete or (expected and not count):
        state = "failed"
    else:
        state = "finished"
    return state, dict(starts=count, charged_kind=meter, charge=1 if count is None else count,
                       completed=int(proof.complete)), proof.saved


def _saved(op, work, names):
    """Bind the independent saved state at first failure, never on a later repair."""
    if not names:
        return {}
    op.check_inputs()
    saved = seal(work, names, outputs=(("saved", None, names),))
    return {key: saved[key] for key in ("products", "outputs")}


def _collect(op, work):
    op.check_inputs()
    files = op.collect(work)
    if not isinstance(files, Files):
        raise TypeError("Missing native artifact declaration")
    return seal(work, files.products, files.copies, files.outputs)


def space_preview(space, *, reserved=None, keep_free=None):
    """Sum peak growth, pending reservations and free-space margin per volume in bytes without scanning or deletion."""
    volumes = {}
    for key, amounts in (("peak", space), ("reserved", reserved), ("keep_free", keep_free)):
        for path, size in (amounts or {}).items():
            folder = Path(path).resolve()
            while not folder.exists():
                if folder.parent == folder:
                    raise FileNotFoundError(folder)
                folder = folder.parent
            device = folder.stat().st_dev
            if device not in volumes:
                volumes[device] = dict(path=str(folder), free=shutil.disk_usage(folder).free,
                                       peak=0, reserved=0, keep_free=0)
            if type(size) is not int or size < 0:
                raise ValueError(f"Specify peak growth or reserved bytes for {path}")
            volumes[device][key] += size
    for v in volumes.values():
        v["shortfall"] = max(0, v["peak"] + v["reserved"] + v["keep_free"] - v["free"])
    return list(volumes.values())


class Run:
    def __init__(self, root, *, limits=None, reserved=None, keep_free=None, wait_s=None, sample_interval_s=None):
        if parent_process() is not None:
            raise PermissionError("Only the main owner may open a native run")
        for seconds in (wait_s, sample_interval_s):
            if seconds is not None and (type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0):
                raise ValueError("Wait time and sampling interval must be finite and positive")
        if sample_interval_s is not None:
            import psutil  # Resolve the optional dependency before any reservation.
        self.wait_s, self.sample_interval_s = wait_s, sample_interval_s
        if limits is not None and (set(limits) != {"fly", "solve"} or any(
                n is not None and (type(n) is not int or n < 0) for n in limits.values())):
            raise ValueError("Specify each limit as nonnegative integer or authorized unlimited None")
        self.root = Path(root).resolve()
        initialize(self.root, limits)
        self.inputs = Inputs(self.root)
        self._lock = Condition()
        self._paused = self._stopped = self._busy = False
        self._running = {}
        self._limiting = ()
        self._reservations = []
        self.reserved, self.keep_free = reserved, keep_free

    @property
    def reservations(self):
        """Newly reserved trial IDs in submission order. Reused work is excluded."""
        return tuple(self._reservations)

    def check_space(self, space):
        for volume in space_preview(space, reserved=self.reserved, keep_free=self.keep_free):
            if volume["shortfall"]:
                raise OSError(f"Insufficient free space on {volume}")

    def scope(self, kind: str, *, compile_first=False, candidate=None, upstream=None, fresh=False,
              retry_of=None, space=None, cores=None) -> Submission:
        """Delegate only the named sequence. Consume each permission before attempting it."""
        _check_repeat(fresh, retry_of)
        if kind not in KINDS or type(compile_first) is not bool or kind == "compile" and compile_first:
            raise ValueError("Explicit operation scope required")
        if cores is not None and (type(cores) is not int or cores < 1):
            raise ValueError("Specify positive native core count")
        expected = "compile" if compile_first else kind

        def send(op):
            nonlocal expected
            if type(op) is not Operation or op.kind != expected:
                raise PermissionError("Unauthorized or already submitted request")
            expected = None
            if op.kind == kind:
                if cores is not None and op.cores != cores:
                    raise PermissionError("Native command differs from requested cores")
                return self.submit(op, candidate=candidate, upstream=upstream, fresh=fresh,
                                   retry_of=retry_of, space=space)
            work = self.submit(op)  # Only the prerequisite compile can reach here.
            expected = kind
            return work

        return Submission(kind, self.inputs, send, cores)

    def publish_finished(self, ident, *, kind):
        """Finish one recorded operation. No reservation, subprocess or fallback to another attempt."""
        return publish(self.root, ident, kind)

    def progress(self):
        with self._lock:
            state = "running" if self._busy else "idle"
            if self._stopped:
                state = "stopping" if self._busy else "stopped"
            elif self._paused:
                state = "pausing" if self._running else "paused"
            active = tuple((r.ident, r.job.operation.method, r.proc.pid, r.job.operation.cores)
                           for r in self._running.values())
            return NativeProgress(state, active, self.reservations, self._limiting)

    def pause(self):
        with self._lock:
            self._paused = True

    def resume(self):
        with self._lock:
            self._paused = False
            self._lock.notify_all()

    def stop(self):
        with self._lock:
            self._stopped = True
            self._lock.notify_all()

    def _space(self, job):
        space = dict(job.space or {})
        space[self.root] = space.get(self.root, 0) + job.operation.peak_bytes
        return space

    def preview(self, job, *, instances, slots, budget, available=local_budget):
        """An upper bound, never permission to start. Reserve remaining growth on every volume."""
        op = job.operation
        with self._lock:
            live = tuple((r.job, r.usage.get("last_memory", (0, 0))) for r in self._running.values())
        other = sum(j.operation.program == op.program for j, _ in live)
        reserved = dict(self.reserved or {})
        cores = rss = commit = growth = future_commit = 0
        for j, (resident, private) in live:
            cores += j.operation.cores
            rss += resident
            commit += private or 0
            growth += max(0, j.memory_bytes-resident)
            future_commit += max(0, j.commit_bytes-(private or 0))
            for path, size in self._space(j).items():
                reserved[path] = reserved.get(path, 0) + size
        volumes = space_preview(self._space(job), reserved=reserved, keep_free=self.keep_free)
        # The current system sample already excludes resident and committed bytes.
        active = Resources(cores, rss, commit)
        pending = Resources(0, growth, future_commit)
        return capacity(max(0, slots.get(op.program, 0)-other), available=available(), each=job.resources,
                        verified=instances, running=len(live), active=active, pending=pending,
                        budget=budget, volumes=volumes)

    def independent(self, jobs, *, slots, budget, maximum=1, verified=1, probe=False, available=local_budget):
        """Submit an approved sequence. Stop new admissions on error and drain healthy siblings."""
        if (type(probe) is not bool or not isinstance(budget, Resources) or not budget.cores
                or any(type(n) is not int or n < 1 for n in (maximum, verified, *slots.values()))):
            raise ValueError("Specify positive program, instance and core ceilings")
        limit = maximum if probe else min(maximum, verified)
        return self._dispatch(jobs, limit, dict(slots), budget, available)

    def submit(self, op: Operation, *, fresh=False, retry_of=None, upstream=None, candidate=None, space=None):
        job = NativeJob(op, 0, 0, space, upstream, candidate, fresh, retry_of)
        results = self._dispatch((job,), 1, None, None, None)
        if not results:
            raise RuntimeError("Native run stopped")
        return results[0]

    def _dispatch(self, jobs, limit, slots, budget, available):
        if parent_process() is not None:
            raise PermissionError("Only the main owner may submit native operations")
        with self._lock:
            if self._stopped:
                return ()
            self._busy = claim_dispatch()
            self._limiting = ()
        try:
            jobs = iter(jobs)
            first = next(jobs, None)
            if first is None:
                return ()
            managed = bool(first.operation.exclusive)
            with (workstation(self.root) if managed else nullcontext()):
                with (ThreadPoolExecutor(limit) if limit > 1 else nullcontext()) as pool:
                    return self._schedule(first, jobs, slots, budget, limit, available, pool, managed)
        finally:
            with self._lock:
                self._busy.release()
                self._busy = False

    def _schedule(self, job, jobs, slots, budget, limit, available, pool, managed):
        pending, results = {}, []

        def receive():
            done = wait(pending, return_when=FIRST_COMPLETED).done
            for future in done:
                index, running = pending.pop(future)
                results[index] = self._finish(running, future)

        try:
            while job is not None:
                with self._lock:
                    while self._paused and not self._stopped and not pending:
                        self._lock.wait()
                    if self._stopped:
                        break
                op = job.operation
                if bool(op.exclusive) != managed:
                    raise ValueError("Do not mix unmanaged processes with workstation jobs")
                # Never register a second copy while the first is still unresolved.
                duplicate = any((op.method, op.kind, op.key, job.upstream) ==
                                (r.job.operation.method, r.job.operation.kind, r.job.operation.key, r.job.upstream)
                                and not job.fresh and not r.job.fresh for _, r in pending.values())
                if pending and (duplicate or self._paused or len(pending) == limit
                                or any(f.done() for f in pending)):
                    receive()
                    continue
                reuse_only = False
                if slots is not None:
                    room = self.preview(job, instances=limit, slots=slots, budget=budget, available=available)
                    self._limiting = room.limiting
                    reuse_only = not room.additional
                    if self._paused or self._stopped:
                        continue
                launched = self._start(job, reuse_only=reuse_only)
                if launched is None:
                    if not pending:
                        raise RuntimeError(f"No native capacity: {self._limiting}")
                    receive()
                    continue
                if isinstance(launched, Path):
                    results.append(launched)
                elif pool is None:
                    results.append(self._finish(launched))
                else:
                    # submit can enqueue work before a new thread fails to start.
                    # Hand off observation only after the pool confirms submission.
                    handoff = Future()
                    try:
                        future = pool.submit(lambda task=handoff: self._wait(task.result()))
                    except BaseException:
                        handoff.cancel()
                        self._finish(launched)
                        raise
                    pending[future] = len(results), launched
                    handoff.set_result(launched)
                    results.append(None)
                job = None if self._stopped else next(jobs, None)
        finally:
            errors = []
            while pending:
                try:
                    receive()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise ExceptionGroup("Native operations failed while draining", errors)
        return tuple(results)

    def _idle(self, op):
        check_idle(op.exclusive, siblings=tuple(r.group for r in self._running.values() if r.group))

    def _start(self, job, *, reuse_only):
        op = job.operation
        op.check_inputs()
        ident, status = reserve(self.root, op.method, op.kind, op.key, job.upstream, active=self._running,
                                reuse_only=reuse_only, inputs=op.inputs,
                                fresh=job.fresh, retry_of=job.retry_of, admit=_admit, candidate=job.candidate)
        if ident is None:
            return None
        if status == "published":
            return asset(self.root, ident)
        if status == "finished":
            return self.publish_finished(ident, kind=op.kind)
        self._reservations.append(ident)
        work = staging_directory(self.root, ident)
        start = perf_counter()
        proc = None
        try:
            self.check_space(self._space(job))
            work.parent.mkdir(exist_ok=True)
            if work.parent.resolve() != work.parent:
                raise ValueError("Linked work directory")
            work.mkdir()
            argv = list(map(str, op.prepare(work)))
            self._idle(op)
            op.check_inputs()
            update_attempt(self.root, ident, status, "running", command=subprocess.list2cmdline(argv),
                           prepare_s=perf_counter()-start)
            status = "running"
            t = perf_counter()
            with (work / "process.log").open("xb") as stream:
                proc, group, created = launch(argv, work, stream, ident, bool(op.exclusive))
            usage = dict(cores=op.cores, created_s=created) if op.exclusive else {}
            update_attempt(self.root, ident, status, status, pid=proc.pid, usage=encode(usage) if usage else None)
            running = _Running(job, ident, proc, group, t, usage)
            with self._lock:
                self._running[ident] = running
            return running
        except BaseException:
            if proc is None:
                update_attempt(self.root, ident, status, "not_started", charge=0)
            else:
                update_attempt(self.root, ident, status, "unknown", pid=proc.pid)
            raise

    def _wait(self, running):
        if self.sample_interval_s is None:
            code = running.proc.wait(timeout=self.wait_s)
        else:
            code = observed_wait(running.proc, running.usage, interval_s=self.sample_interval_s, timeout=self.wait_s)
            running.usage.pop("last_memory", None)
        drain(running.group, None if self.wait_s is None else running.start + self.wait_s, running.usage)
        return code, perf_counter() - running.start

    def _finish(self, running, future=None):
        job, ident, proc, group, _, usage = running
        op, status = job.operation, "running"
        work = staging_directory(self.root, ident)
        try:
            code, elapsed = future.result() if future else self._wait(running)
        except BaseException:
            partial = encode(dict(usage, coverage="partial")) if usage else None
            update_attempt(self.root, ident, status, "unknown", pid=proc.pid, usage=partial)
            raise
        finally:
            with self._lock:
                self._running.pop(ident)
        timing = dict(exit_code=code, process_s=elapsed)
        if usage:
            timing["usage"] = encode(usage)
        collect_start = perf_counter()
        try:
            self._idle(op)
            state, facts, saved = _outcome(op, work, code)
        except Exception:
            update_attempt(self.root, ident, status, "unknown", **timing)
            raise
        try:
            if state != "finished":
                raise RuntimeError(f"{state} {code} {work}")
            facts.update(_collect(op, work))
        except BaseException:
            if state != "unknown":
                state = "failed"
                facts.update(_saved(op, work, saved))
            raise
        finally:
            timing["collect_s"] = perf_counter() - collect_start
            update_attempt(self.root, ident, status, state, **timing, **facts)
        return self.publish_finished(ident, kind=op.kind)

    def reconcile(self, ident, op: Operation, *, started, evidence, complete=False, upstream=None):
        """Reconcile after manual process and evidence checks using original criteria. Never launch."""
        with (workstation(self.root, recovering=True) if op.exclusive else nullcontext()):
            return self._reconcile(ident, op, started, evidence, complete, upstream)

    def _reconcile(self, ident, op, started, evidence, complete, upstream):
        row = attempt(self.root, ident)
        if (row["status"] not in ("running", "reserved", "failed", "unknown")
                or (row["method"], row["kind"], row["key"], row["upstream"])
                != (op.method, op.kind, op.key, upstream)):
            raise ValueError("Trial or native request mismatch")
        if type(started) is not bool or type(complete) is not bool or not evidence.strip() or (complete and not started):
            raise ValueError("Native evidence required")
        work = staging_directory(self.root, ident)
        usage = decode(row["usage"]) if row["usage"] else {}
        check_idle(op.exclusive, pid=row["pid"], ident=ident, created=usage.get("created_s"),
                   work=work if op.exclusive else None)
        state, facts, saved = _outcome(op, work, row["exit_code"])
        if ((row["starts"] or 0) > (facts["starts"] or 0)
                or row["charged_kind"] and row["charged_kind"] != facts["charged_kind"]
                or row["completed"] and not facts["completed"]
                or started and facts["charged_kind"] and facts["starts"] == 0
                or not started and (facts["starts"] or facts["completed"])):
            raise ValueError("Launch evidence conflict, retain original trial for review")
        if complete:
            if (state != "finished" or not (work/"process.log").is_file()
                    or row["status"] in ("failed", "reserved") or row["products"]):
                raise ValueError("Missing completion evidence or result validation")
            facts.update(_collect(op, work))
        else:
            state = "failed" if started else "not_started"
            if started and row["status"] in ("unknown", "running") and facts["starts"] == 1:
                facts.update(_saved(op, work, saved))
            if not started:
                facts.update(charge=0, starts=0)
        update_attempt(self.root, ident, row["status"], state, evidence=evidence, **facts)
        if complete:
            return self.publish_finished(ident, kind=op.kind)
