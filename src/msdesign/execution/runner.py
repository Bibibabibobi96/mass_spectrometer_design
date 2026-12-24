"""Serial native calls preserve workspaces on failure or uncertainty."""
from math import isfinite
from multiprocessing import parent_process
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
from typing import NamedTuple

from ..invocations.operation import KINDS, Evidence, Files, Operation, Submission
from ..store.assets import Inputs, asset, publish, seal, staging_directory
from ..store.index import attempt, attempt_costs, encode, initialize, reserve, update_attempt
from .monitoring import observed_wait


class NativeCost(NamedTuple):
    attempts: int
    fly_starts: int
    solve_starts: int
    fly_charged: int
    solve_charged: int
    unresolved: tuple[str, ...]
    process_s: float | None


def native_cost(root, idents):
    """Known starts and cumulative process time, independent of position count."""
    starts = {"fly": 0, "solve": 0}
    charges = starts.copy()
    pending = []
    elapsed = 0.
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
        elapsed = None if elapsed is None or row["process_s"] is None else elapsed + row["process_s"]
    return NativeCost(count, starts["fly"], starts["solve"], charges["fly"], charges["solve"],
                      tuple(pending), elapsed)


def check_idle(prefixes, *, pid=None):
    """Block publication and recovery while a known writer may still be active."""
    if os.name == "nt" and (prefixes or pid):
        names = tuple(b'"' + name.lower().encode("ascii") for name in prefixes)
        tasks = subprocess.check_output(["tasklist", "/fo", "csv", "/nh"],
                                        creationflags=subprocess.CREATE_NO_WINDOW)
        for line in tasks.lower().splitlines():
            if pid and line.split(b'","', 2)[1:2] == [str(pid).encode("ascii")]:
                raise RuntimeError(f"Original process still running {pid}")
            if line.startswith(names):
                raise RuntimeError(f"Native software busy, earlier research takes precedence {line[:55]!r}")
    elif pid:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        raise RuntimeError(f"Original process still running {pid}")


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
    return {"products": seal(work, names)["products"]}


def _collect(op, work):
    op.check_inputs()
    files = op.collect(work)
    if not isinstance(files, Files):
        raise TypeError("Missing native artifact declaration")
    return seal(work, files.products, files.copies)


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
              retry_of=None, space=None) -> Submission:
        """Delegate only the named sequence. Consume each permission before attempting it."""
        _check_repeat(fresh, retry_of)
        if kind not in KINDS or type(compile_first) is not bool or kind == "compile" and compile_first:
            raise ValueError("Explicit operation scope required")
        expected = "compile" if compile_first else kind

        def send(op):
            nonlocal expected
            if type(op) is not Operation or op.kind != expected:
                raise PermissionError("Unauthorized or already submitted request")
            expected = None
            if op.kind == kind:
                return self.submit(op, candidate=candidate, upstream=upstream, fresh=fresh,
                                   retry_of=retry_of, space=space)
            work = self.submit(op)  # Only the prerequisite compile can reach here.
            expected = kind
            return work

        return Submission(kind, self.inputs, send)

    def publish_finished(self, ident, *, kind):
        """Finish one recorded operation. No reservation, subprocess or fallback to another attempt."""
        return publish(self.root, ident, kind)

    def submit(self, op: Operation, *, fresh=False, retry_of=None, upstream=None, candidate=None, space=None):
        if parent_process() is not None:
            raise PermissionError("Only the main owner may submit native operations")
        if type(op) is not Operation:
            raise TypeError("Specify a complete native request")
        _check_repeat(fresh, retry_of)
        op.check_inputs()
        ident, status = reserve(self.root, op.method, op.kind, op.key, upstream,
                                fresh=fresh, retry_of=retry_of, admit=_admit, candidate=candidate)
        if status == "published":
            return asset(self.root, ident)
        if status == "finished":
            return self.publish_finished(ident, kind=op.kind)
        self._reservations.append(ident)
        work = staging_directory(self.root, ident)
        start = perf_counter()
        proc = None
        usage = {}
        try:
            required = dict(space or {})
            required[work] = required.get(work, 0) + op.peak_bytes
            self.check_space(required)
            work.mkdir()
            argv = list(map(str, op.prepare(work)))
            check_idle(op.exclusive)
            op.check_inputs()
            update_attempt(self.root, ident, status, "running", command=subprocess.list2cmdline(argv),
                           prepare_s=perf_counter()-start)
            status = "running"
            t = perf_counter()
            with (work / "process.log").open("xb") as stream:
                proc = subprocess.Popen(argv, cwd=work, stdout=stream, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            update_attempt(self.root, ident, status, status, pid=proc.pid)
            if self.sample_interval_s is None:
                code = proc.wait(timeout=self.wait_s)
            else:
                code = observed_wait(proc, usage, interval_s=self.sample_interval_s, timeout=self.wait_s)
        except BaseException:
            if proc is None:
                update_attempt(self.root, ident, status, "not_started", charge=0)
            else:
                partial = encode(dict(usage, coverage="partial")) if usage else None
                update_attempt(self.root, ident, status, "unknown", pid=proc.pid, usage=partial)
            raise
        timing = dict(exit_code=code, process_s=perf_counter()-t)
        if usage:
            timing["usage"] = encode(usage)
        collect_start = perf_counter()
        try:
            check_idle(op.exclusive)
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
        row = attempt(self.root, ident)
        if (row["status"] not in ("running", "reserved", "failed", "unknown")
                or (row["method"], row["kind"], row["key"], row["upstream"])
                != (op.method, op.kind, op.key, upstream)):
            raise ValueError("Trial or native request mismatch")
        if type(started) is not bool or type(complete) is not bool or not evidence.strip() or (complete and not started):
            raise ValueError("Native evidence required")
        work = staging_directory(self.root, ident)
        check_idle(op.exclusive, pid=row["pid"])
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
