"""串行原生调用。失败和状态不明均保留原工作目录。"""
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

from ..invocations.operation import KINDS, Evidence, Files, Operation, Submission
from ..store.assets import Inputs, asset, publish, seal, staging_directory
from ..store.index import attempt, initialize, reserve, update_attempt


def check_idle(prefixes, *, pid=None):
    """Block publication and recovery while a known writer may still be active."""
    if os.name == "nt" and (prefixes or pid):
        names = tuple(b'"' + name.lower().encode("ascii") for name in prefixes)
        tasks = subprocess.check_output(["tasklist", "/fo", "csv", "/nh"],
                                        creationflags=subprocess.CREATE_NO_WINDOW)
        for line in tasks.lower().splitlines():
            if pid and line.split(b'","', 2)[1:2] == [str(pid).encode("ascii")]:
                raise RuntimeError(f"原进程仍在运行 {pid}")
            if line.startswith(names):
                raise RuntimeError(f"原生程序占用，旧研究优先 {line[:55]!r}")
    elif pid:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        raise RuntimeError(f"原进程仍在运行 {pid}")


def _admit(kind, *, busy, failed, grant, spent):
    if busy:
        raise RuntimeError("存在在途或待核试次，请先核对原生证据")
    if failed:
        raise RuntimeError("存在失败试次，核查后方可显式重试")
    if kind not in ("fly", "solve"):
        return 0
    if grant is None:
        raise PermissionError("此工作根没有本批原生额度")
    if grant[kind] is not None and spent >= grant[kind]:
        raise RuntimeError(f"{kind} 额度用尽")
    return 1


def _outcome(op, work, code):
    proof = op.observe(work, code)
    if not isinstance(proof, Evidence):
        raise TypeError("缺少原生凭据")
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
        raise TypeError("缺少原生产物声明")
    return seal(work, files.products, files.copies)


def space_preview(space, *, reserved=None, keep_free=None):
    """按实际卷合计新增峰值、未落盘预留和最低留空，单位 B。不会扫描或删除文件。"""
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
                raise ValueError(f"{path} 需给出新增峰值或预留字节数")
            volumes[device][key] += size
    for v in volumes.values():
        v["shortfall"] = max(0, v["peak"] + v["reserved"] + v["keep_free"] - v["free"])
    return list(volumes.values())


class Run:
    def __init__(self, root, *, limits=None, reserved=None, keep_free=None, wait_s=None):
        if wait_s is not None and (type(wait_s) not in (int, float) or not isfinite(wait_s) or wait_s <= 0):
            raise ValueError("等待时间必须为正有限秒数")
        self.wait_s = wait_s
        if limits is not None and (set(limits) != {"fly", "solve"} or any(
                n is not None and (type(n) is not int or n < 0) for n in limits.values())):
            raise ValueError("须逐项明确本批额度，非负整数或已授权的不限次 None")
        self.root = Path(root).resolve()
        initialize(self.root, limits)
        self.inputs = Inputs(self.root)
        self.reserved, self.keep_free = reserved, keep_free

    def check_space(self, space):
        for volume in space_preview(space, reserved=self.reserved, keep_free=self.keep_free):
            if volume["shortfall"]:
                raise OSError(f"可用空间不足 {volume}")

    def scope(self, kind: str, *, compile_first=False, candidate=None, upstream=None, fresh=False) -> Submission:
        """Delegate only the named sequence. Consume each permission before attempting it."""
        if (kind not in KINDS or type(compile_first) is not bool or type(fresh) is not bool
                or kind == "compile" and compile_first):
            raise ValueError("需要明确的操作范围")
        expected = "compile" if compile_first else kind

        def send(op):
            nonlocal expected
            if type(op) is not Operation or op.kind != expected:
                raise PermissionError("请求超出授权动作或已提交")
            expected = None
            if op.kind == kind:
                return self.submit(op, candidate=candidate, upstream=upstream, fresh=fresh)
            work = self.submit(op)  # Only the prerequisite compile can reach here.
            expected = kind
            return work

        return Submission(kind, self.inputs, send)

    def publish_finished(self, ident, *, kind):
        """Finish one recorded operation. No reservation, subprocess or fallback to another attempt."""
        return publish(self.root, ident, kind)

    def submit(self, op: Operation, *, fresh=False, upstream=None, candidate=None, space=None):
        if type(op) is not Operation or type(fresh) is not bool:
            raise TypeError("需要完整原生请求和明确的独立重算选择")
        op.check_inputs()
        ident, status = reserve(self.root, op.method, op.kind, op.key, upstream,
                                fresh=fresh, admit=_admit, candidate=candidate)
        if status == "published":
            return asset(self.root, ident)
        if status == "finished":
            return self.publish_finished(ident, kind=op.kind)
        work = staging_directory(self.root, ident)
        start = perf_counter()
        proc = None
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
            code = proc.wait(timeout=self.wait_s)
        except BaseException:
            if proc is None:
                update_attempt(self.root, ident, status, "not_started", charge=0)
            else:
                update_attempt(self.root, ident, status, "unknown", pid=proc.pid)
            raise
        timing = dict(exit_code=code, process_s=perf_counter()-t)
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
            update_attempt(self.root, ident, status, state, **timing, **facts)
        return self.publish_finished(ident, kind=op.kind)

    def reconcile(self, ident, op: Operation, *, started, evidence, complete=False, upstream=None):
        """人工核查进程与原生证据后补登。复用同一请求的判据，永不启动进程。"""
        row = attempt(self.root, ident)
        if (row["status"] not in ("running", "reserved", "failed", "unknown")
                or (row["method"], row["kind"], row["key"], row["upstream"])
                != (op.method, op.kind, op.key, upstream)):
            raise ValueError("试次或原生请求不匹配")
        if type(started) is not bool or type(complete) is not bool or not evidence.strip() or (complete and not started):
            raise ValueError("需要原生证据")
        work = staging_directory(self.root, ident)
        check_idle(op.exclusive, pid=row["pid"])
        state, facts, saved = _outcome(op, work, row["exit_code"])
        if ((row["starts"] or 0) > (facts["starts"] or 0)
                or row["charged_kind"] and row["charged_kind"] != facts["charged_kind"]
                or row["completed"] and not facts["completed"]
                or started and facts["charged_kind"] and facts["starts"] == 0
                or not started and (facts["starts"] or facts["completed"])):
            raise ValueError("启动证据冲突，保留原始试次待核")
        if complete:
            if (state != "finished" or not (work/"process.log").is_file()
                    or row["status"] in ("failed", "reserved") or row["products"]):
                raise ValueError("缺少完成依据或结果校验")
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
