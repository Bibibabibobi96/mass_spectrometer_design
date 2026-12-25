"""One native owner. Only waiting and measurement may leave the dispatch thread."""
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from math import isfinite
from multiprocessing import parent_process
from pathlib import Path
import subprocess
from threading import Condition
from time import perf_counter
from typing import NamedTuple

from ..invocations.operation import KINDS, Evidence, Files, Operation, Submission
from ..store.assets import Inputs, asset, protect_inputs, publish, seal, staging_directory
from ..store.index import attempt, attempt_costs, decode, encode, has_index, initialize, reserve, update_attempt, variants
from .monitoring import observed_wait, workspace_sample
from .space import Space, SpaceError, estimate
from .ownership import check_idle, claim_dispatch, drain, launch, release_readers, workstation
from .resources import Capacity, Resources, capacity, local_budget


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

    @property
    def reuse_group(self):
        op = self.operation
        return op.method, op.kind, op.coverage[0] if op.coverage else op.key, self.upstream


def _lookup(root, job):
    op = job.operation
    op.check_inputs()
    if not has_index(root):
        return None, None, None
    ident, status = reserve(root, op.method, op.kind, op.key, job.upstream, lookup=True, fresh=job.fresh,
                            retry_of=job.retry_of, candidate=job.candidate, admit=_admit)
    if not ident and op.coverage and job.candidate is None and not job.fresh and job.retry_of is None:
        base, covers = op.coverage
        choices, withdrawn = variants(root, op.method, op.kind, base, job.upstream)
        for other in choices:
            work = asset(root, other)
            if covers(work):
                return other, "published", work
        if withdrawn:
            status = "withdrawn"
    if status == "withdrawn":
        raise FileNotFoundError("Published product withdrawn. Review recovery before computing")
    return ident, status, asset(root, ident) if status == "published" else None


def preview_native(root, job, *, storage=None, instances=1, available=local_budget):
    """Return (existing ID, state, additional workspace estimate) without opening a writable batch."""
    root = Path(root).resolve()
    ident, status, _ = _lookup(root, job)
    if ident:
        return ident, status, estimate(())
    plan = (storage or Space()).estimate(root, job.operation, instances=instances, available=available)
    return None, job.operation.kind, plan


class _Running(NamedTuple):
    job: NativeJob
    ident: str
    proc: subprocess.Popen
    group: object
    start: float
    usage: dict
    readers: ExitStack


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


class Run:
    def __init__(self, root, *, limits=None, storage=None, wait_s=None, sample_interval_s=None):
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
        self.space = storage or Space()
        self._paused_for_disk = False

    @property
    def reservations(self):
        """Newly reserved trial IDs in submission order. Reused work is excluded."""
        return tuple(self._reservations)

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
        usage = self._recovery_usage(attempt(self.root, ident))
        return self._publish_finished(ident, kind, usage)

    def _recovery_usage(self, row):
        usage = decode(row["usage"]) if row["usage"] else {}
        if disk := usage.get("disk"):
            self.space._recovery_record(disk["token"])
        return usage

    def _publish_finished(self, ident, kind, usage):
        try:
            path = publish(self.root, ident, kind)
        except BaseException:
            if "disk" in usage:
                self._release(ident)
            raise
        self._release(ident, usage)
        return path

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

    def _amounts(self, job, plan):
        amounts = dict(job.space or {})
        if plan.peak is None:
            raise SpaceError(f"Missing growth basis or exploration allocation: {plan.parts}")
        if plan.peak or amounts:
            amounts[self.root] = amounts.get(self.root, 0) + plan.peak
        return amounts

    def preview(self, job, *, instances, slots, budget, available=local_budget, _plan=None):
        """A current upper bound for new work, not authorization to start."""
        op = job.operation
        plan = _plan or self.space.estimate(self.root, op, instances=instances, available=available)
        with self._lock:
            live = tuple((r.job, r.usage.get("last_memory", (0, 0))) for r in self._running.values())
        other = sum(j.operation.program == op.program for j, _ in live)
        cores = rss = commit = growth = future_commit = 0
        for j, (resident, private) in live:
            cores += j.operation.cores
            rss += resident
            commit += private or 0
            growth += max(0, j.memory_bytes-resident)
            future_commit += max(0, j.commit_bytes-(private or 0))
        if plan.peak is None:
            return Capacity(0, ("disk_unknown",))
        amounts = self._amounts(job, plan)
        volumes = self.space.preview(amounts, exploratory=plan.exploratory) if amounts else ()
        active = Resources(cores, rss, commit)
        pending = Resources(0, growth, future_commit)
        return capacity(max(0, slots.get(op.program, 0)-other), available=available(), each=job.resources,
                        verified=1 if plan.exploratory else instances, running=len(live), active=active,
                        pending=pending, budget=budget, volumes=volumes)

    def independent(self, jobs, *, slots, budget, maximum=1, verified=1, probe=False, available=local_budget,
                    exact=False):
        """Submit an approved sequence. Stop new admissions on error and drain healthy siblings."""
        if (type(probe) is not bool or type(exact) is not bool or not isinstance(budget, Resources) or not budget.cores
                or any(type(n) is not int or n < 1 for n in (maximum, verified, *slots.values()))):
            raise ValueError("Specify positive program, instance and core ceilings")
        limit = maximum if probe else min(maximum, verified)
        if not exact:
            return self._dispatch(jobs, limit, dict(slots), budget, available)
        # One explicit simultaneous group. Never silently turn a comparison into sequential repeats.
        jobs = tuple(jobs)
        if (len(jobs) != maximum or limit != maximum
                or not all(j.fresh and j.resources.memory_bytes and j.resources.commit_bytes for j in jobs)):
            raise ValueError("Exact concurrency requires one authorized group of independent repeats")
        amounts, remaining = {}, dict(slots)
        for j in jobs:
            op = j.operation
            plan = self.space.estimate(self.root, op, instances=limit, available=available)
            if remaining.get(op.program, 0) < 1 or plan.exploratory and maximum > 1:
                raise RuntimeError("Insufficient slots or unmeasured operation in exact group")
            remaining[op.program] -= 1
            for path, size in self._amounts(j, plan).items():
                amounts[path] = amounts.get(path, 0) + size
        total = Resources(sum(j.operation.cores for j in jobs), sum(j.memory_bytes for j in jobs),
                          sum(j.commit_bytes for j in jobs))
        volumes = self.space.preview(amounts) if amounts and self.space.in_study else ()
        room = capacity(1, available=available(), each=total, budget=budget, volumes=volumes)
        if not room.additional:
            error = SpaceError if any(k.startswith("disk") for k in room.limiting) else RuntimeError
            raise error(f"Insufficient resources for exact concurrency: {room.limiting}")
        with (self.space.study(amounts) if amounts and not self.space.in_study else nullcontext()):
            result = self._dispatch(jobs, limit, dict(slots), budget, available, exact=True)
            if len(result) != maximum:
                raise RuntimeError("Exact concurrency interrupted")
            return result

    def submit(self, op: Operation, *, fresh=False, retry_of=None, upstream=None, candidate=None, space=None):
        job = NativeJob(op, 0, 0, space, upstream, candidate, fresh, retry_of)
        results = self._dispatch((job,), 1, None, None, None)
        if not results:
            raise RuntimeError("Native run stopped")
        return results[0]

    def _dispatch(self, jobs, limit, slots, budget, available, exact=False):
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
                    return self._schedule(first, jobs, slots, budget, limit, available, pool, managed, exact)
        finally:
            with self._lock:
                self._busy.release()
                self._busy = False

    def _schedule(self, job, jobs, slots, budget, limit, available, pool, managed, exact):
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
                # A broader recording in progress may already cover this request.
                duplicate = not job.fresh and any(not r.job.fresh and job.reuse_group == r.job.reuse_group
                                                  for _, r in pending.values())
                if pending and (duplicate or self._paused or len(pending) == limit
                                or any(f.done() for f in pending)):
                    if exact:
                        raise RuntimeError("Exact concurrency not achieved")
                    receive()
                    continue
                launched = self._start(job, limit, slots, budget, available, wait_for_disk=bool(pending) and not exact)
                if launched is None:
                    if not pending or exact:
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
                    if exact and any(r.proc.poll() is not None for _, r in pending.values()):
                        raise RuntimeError("Exact concurrency not achieved")
                job = None if self._stopped else next(jobs, None)
        finally:
            errors = []
            while pending:
                try:
                    receive()
                except BaseException as exc:
                    errors.append(exc)
            if errors:
                raise BaseExceptionGroup("Native operations failed while draining", errors)
        return tuple(results)

    def _idle(self, op):
        check_idle(op.exclusive, siblings=tuple(r.group for r in self._running.values() if r.group))

    def _start(self, job, limit, slots, budget, available, *, wait_for_disk):
        op = job.operation
        ident, status, published = _lookup(self.root, job)
        match = self.root, op.method, op.kind, op.key, job.upstream
        options = dict(active=self._running, inputs=op.inputs, fresh=job.fresh, retry_of=job.retry_of,
                       admit=_admit, candidate=job.candidate)
        if ident:
            if job.candidate is not None:
                ident, status = reserve(*match, **options, expected=ident)
            return published if published is not None else self.publish_finished(ident, kind=op.kind)
        if self._paused_for_disk:
            raise SpaceError("Review incomplete disk observation")
        plan = self.space.estimate(self.root, op, instances=limit, available=available or local_budget)
        if slots is not None:
            room = self.preview(job, instances=limit, slots=slots, budget=budget, available=available, _plan=plan)
            self._limiting = room.limiting
            if not room.additional or self._paused or self._stopped:
                return None
        amounts = self._amounts(job, plan)
        try:
            token = self.space._claim(amounts, root=self.root, exploratory=plan.exploratory)
        except SpaceError:
            self._limiting = ("disk",)
            if not wait_for_disk:
                raise
            return None
        usage = {}
        try:
            if token:
                usage["disk"] = dict(token=token, scale=op.scale, plan=plan.peak, example=plan.example,
                                     method=1, observed=0, coverage="stages", samples=0, exploratory=plan.exploratory,
                                     conditions=plan.conditions, final_plan=plan.final, retained_plan=plan.retained,
                                     parts=[(g.name, g.peak, g.basis) for g in plan.parts])
            ident, status = reserve(*match, **options, usage=encode(usage) if usage else None)
        except BaseException:
            self.space._end(token, unused=True)
            raise
        if status != "reserved":
            self.space._end(token, unused=True)
            return (asset(self.root, ident) if status == "published"
                    else self.publish_finished(ident, kind=op.kind))
        self._reservations.append(ident)
        work = staging_directory(self.root, ident)
        start = perf_counter()
        proc = group = None
        readers = ExitStack()
        try:
            if token:
                self._sample(work, usage, initial=True)
            work.parent.mkdir(exist_ok=True)
            if work.parent.resolve() != work.parent:
                raise ValueError("Linked work directory")
            work.mkdir()
            argv = list(map(str, op.prepare(work)))
            if op.read_only:
                protect_inputs(readers, op.read_only)
            self._idle(op)
            op.check_inputs()
            if token:
                self._sample(work, usage, check=amounts)
            update_attempt(self.root, ident, status, "running", command=subprocess.list2cmdline(argv),
                           prepare_s=perf_counter()-start)
            status = "running"
            t = perf_counter()
            with (work / "process.log").open("xb") as stream:
                proc, group, created = launch(argv, work, stream, ident, bool(op.exclusive))
            if op.exclusive:
                usage.update(cores=op.cores, created_s=created)
            update_attempt(self.root, ident, status, status, pid=proc.pid, usage=encode(usage) if usage else None)
            running = _Running(job, ident, proc, group, t, usage, readers)
            with self._lock:
                self._running[ident] = running
            return running
        except BaseException:
            if op.read_only:
                release_readers(readers, proc, group)
            if proc is None:
                if token:
                    self._final_sample(work, usage)
                update_attempt(self.root, ident, status, "not_started", charge=0, usage=encode(usage) if usage else None)
                if token:
                    self._release(ident, usage)
            else:
                update_attempt(self.root, ident, status, "unknown", pid=proc.pid)
            raise

    def _sample(self, work, usage, *, finishing=False, initial=False, check=None):
        disk = usage["disk"]
        if initial:
            size = credit = 0
        else:
            size, credit = workspace_sample(work)
        dev = str(self.root.stat().st_dev)
        disk["observed"] = max(disk["observed"], size)
        if finishing:
            disk["final"] = size
        if check or finishing or disk.get("current") != (size, credit):
            disk["device"] = dev
            self.space._update(disk["token"], dev, disk["plan"], trial=work.name,
                               observed=size, credit=credit, finishing=finishing, check=check)
            disk["current"] = size, credit

    def _final_sample(self, work, usage):
        try:
            self._sample(work, usage, finishing=True)
        except Exception as error:
            usage["disk"].update(coverage="partial", error=str(error))
            self._paused_for_disk = True

    def _wait(self, running):
        disk = running.usage.get("disk")
        def sample():
            try:
                self._sample(staging_directory(self.root, running.ident), running.usage)
                disk["samples"] += 1
                if disk["coverage"] == "stages":
                    disk["coverage"] = "sampled"
            except Exception as error:
                disk.update(coverage="partial", error=str(error))
                self._paused_for_disk = True

        if self.sample_interval_s is None and not disk:
            code = running.proc.wait(timeout=self.wait_s)
        else:
            code = observed_wait(running.proc, running.usage, interval_s=self.sample_interval_s or 1.,
                                 timeout=self.wait_s, sample=sample if disk else None)
            running.usage.pop("last_memory", None)
        drain(running.group, None if self.wait_s is None else running.start + self.wait_s, running.usage)
        return code, perf_counter() - running.start

    def _release(self, ident, terminal=None):
        if terminal is None:
            row = attempt(self.root, ident)
            if row["status"] not in ("published", "failed", "not_started") or not row["usage"]:
                return
            terminal = decode(row["usage"])
        if disk := terminal.get("disk"):
            self.space._end(disk["token"], disk=disk, trial=(str(self.root), ident))

    def _finish(self, running, future=None):
        terminal = None
        try:
            result = self._complete(running, future)
            terminal = running.usage
            return result
        finally:
            if running.job.operation.read_only:
                release_readers(running.readers, running.proc, running.group)
            with self._lock:
                self._running.pop(running.ident)
            if "disk" in running.usage:
                self._release(running.ident, terminal)

    def _complete(self, running, future):
        job, ident, proc, group, _, usage, _ = running
        op, status = job.operation, "running"
        work = staging_directory(self.root, ident)
        try:
            code, elapsed = future.result() if future else self._wait(running)
        except BaseException:
            if "disk" in usage:
                usage["disk"]["coverage"] = "partial"
            partial = encode(dict(usage, coverage="partial")) if usage else None
            update_attempt(self.root, ident, status, "unknown", pid=proc.pid, usage=partial)
            raise
        timing = dict(exit_code=code, process_s=elapsed)
        collect_start = perf_counter()
        try:
            self._idle(op)
            state, facts, saved = _outcome(op, work, code)
        except Exception:
            update_attempt(self.root, ident, status, "unknown", usage=encode(usage) if usage else None, **timing)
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
            if "disk" in usage:
                self._final_sample(work, usage)
            if usage:
                timing["usage"] = encode(usage)
            timing["collect_s"] = perf_counter() - collect_start
            update_attempt(self.root, ident, status, state, **timing, **facts)
        return publish(self.root, ident, op.kind)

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
        usage = self._recovery_usage(row)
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
        if "disk" in usage:
            disk = dict(usage["disk"], coverage="partial")
            if work.is_dir():
                current, _ = workspace_sample(work)
                disk.update(final=current, observed=max(current, disk["observed"]))
            usage = dict(usage, disk=disk)
            facts["usage"] = encode(usage)
        update_attempt(self.root, ident, row["status"], state, evidence=evidence, **facts)
        if complete:
            return self._publish_finished(ident, op.kind, usage)
        self._release(ident, usage)
