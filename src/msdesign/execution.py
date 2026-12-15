"""串行原生调用。失败和状态不明均保留原工作目录。"""
from pathlib import Path
from time import perf_counter
import os
import subprocess
from .store.index import initialize, reserve, transaction
from .store.assets import asset, publish, fingerprint


def check_idle():
    if os.name == 'nt':
        tasks = subprocess.check_output(['tasklist','/fo','csv','/nh'],creationflags=subprocess.CREATE_NO_WINDOW)
        for line in tasks.lower().splitlines():
            if line.startswith((b'"simion', b'"comsol')):
                raise RuntimeError(f"原生程序占用，旧研究优先 {line[:55]!r}")


def _outcome(work, kind, code):
    # 只读主进程 stdout，避免 batch.log 转发的同一记录重复计费。
    log = (work/"process.log").read_bytes().splitlines()
    solves = log.count(b"MSDESIGN_COMSOL_SOLVE_START")
    marker = work/"fly_started"
    started = marker.is_file() and marker.read_bytes()==b"started\n"
    flies = max(int(started),log.count(b"MSDESIGN_FLY_STARTED"))
    if (solves and kind!="solve") or (flies and kind!="fly") or solves+flies>1:
        return "unknown",max(1,solves+flies)
    if kind=="fly":
        if not started:
            return "unknown",1
        end = work/"fly_completed"
        raw = work/"trajectory.csv"
        if not (end.is_file() and end.read_bytes()==b"completed\n" and raw.is_file() and raw.stat().st_size):
            return "failed",1
    if kind=="solve":
        if not solves:
            return "unknown",1
        if b"MSDESIGN_COMSOL_COMPLETE" not in log[log.index(b"MSDESIGN_COMSOL_SOLVE_START")+1:]:
            return "failed",1
    return ("failed" if code else "finished"),solves+flies


class Run:
    def __init__(self, root, *, simion=None, limits=None):
        self.root = Path(root).resolve()
        self.simion = Path(simion) if simion else None
        initialize(self.root, limits)

    def native(self, kind, key, prepare, *, fresh=False, upstream=None, validate=None):
        ident, status = reserve(self.root, kind, key, fresh, upstream)
        if status in ("published", "finished"):
            path = asset(self.root, ident) if status == "published" else publish(self.root, ident)
            if validate:
                validate(path)
            return path
        work = self.root / ("tmp-"+ident)
        start = perf_counter()
        try:
            work.mkdir()
            argv = list(map(str,prepare(work)))
            settings = work/"input.properties"
            if settings.exists():
                operation = next((line for line in settings.read_text(encoding="ascii").splitlines()
                                  if line.startswith("operation=")), "")
                if operation and operation.endswith("-solve") != (kind=="solve"):
                    raise ValueError("模型动作与预留类型不符")
            check_idle()
            with transaction(self.root) as db:
                db.execute("UPDATE attempts SET command=?,prepare_s=?,status='running' WHERE id=?",
                           (subprocess.list2cmdline(argv),perf_counter()-start,ident))
            t = perf_counter()
            with (work / "process.log").open("wb") as stream:
                proc = subprocess.Popen(argv,cwd=work,stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except Exception:
            with transaction(self.root) as db:
                db.execute("UPDATE attempts SET status='not_started',charge=0 WHERE id=?", (ident,))
            raise
        with transaction(self.root) as db:
            db.execute("UPDATE attempts SET pid=? WHERE id=?", (proc.pid,ident))
        code = proc.wait()
        elapsed = perf_counter()-t
        state, cost = _outcome(work,kind,code)
        if state == 'finished' and validate:
            try:
                validate(work)
            except Exception:
                state = 'failed'
                raise
            finally:
                self._record(ident,state,cost,code,elapsed)
        else:
            self._record(ident,state,cost,code,elapsed)
        if state != 'finished':
            raise RuntimeError(f"{state} {code} {work}")
        return publish(self.root,ident)

    def _record(self, ident, state, cost, code, elapsed):
        with transaction(self.root) as db:
            db.execute("UPDATE attempts SET status=?,charge=?,exit_code=?,process_s=? WHERE id=?",
                       (state,cost,code,elapsed,ident))

    def reconcile(self, ident, *, started, evidence, complete=False, validate=None):
        """人工核查日志和进程后补登。没有完成依据不得补发。"""
        if not evidence.strip() or (complete and not started):
            raise ValueError("需要原生证据")
        with transaction(self.root) as db:
            row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
        if not row or row["status"] not in ("running","reserved","failed","unknown"):
            raise ValueError(ident)
        work = self.root/("tmp-"+ident)
        kind = row["kind"]
        state = "failed" if started else "not_started"
        cost = int(started and kind in ("solve","fly"))
        if (work/"process.log").exists():
            observed, n = _outcome(work,kind,row["exit_code"])
            if n>cost or (started and observed=="unknown"):
                raise ValueError("启动证据冲突，保留原始试次待核")
            if complete:
                if observed!="finished" or (kind!="fly" and validate is None):
                    raise ValueError("缺少完成依据或结果校验")
                if validate:
                    validate(work)
                state="finished"
        elif complete or (not started and (work/"fly_started").exists()):
            raise ValueError("无法核实原生结果")
        with transaction(self.root) as db:
            changed = db.execute("UPDATE attempts SET status=?,charge=?,evidence=? WHERE id=? AND status=?",
                                 (state,cost,evidence,ident,row["status"]))
            if changed.rowcount!=1:
                raise ValueError("试次状态已改变")
        if complete:
            return publish(self.root,ident)
