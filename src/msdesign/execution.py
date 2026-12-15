"""串行原生调用。失败和状态不明均保留原工作目录。"""
from pathlib import Path
from time import perf_counter
import os
import subprocess
from .store.index import initialize, reserve, transaction
from .store.assets import asset, publish


def check_idle():
    if os.name == 'nt':
        tasks = subprocess.check_output(['tasklist','/fo','csv','/nh'],creationflags=subprocess.CREATE_NO_WINDOW)
        for line in tasks.lower().splitlines():
            if line.startswith((b'"simion', b'"comsol')):
                raise RuntimeError(f"原生程序占用，旧研究优先 {line[:55]!r}")


class Run:
    def __init__(self, root, *, simion=None):
        self.root = Path(root).resolve()
        self.simion = Path(simion) if simion else None
        initialize(self.root)

    def native(self, kind, key, prepare, *, fresh=False, upstream=None, validate=None):
        ident, status = reserve(self.root, kind, key, fresh, upstream)
        if status == "published":
            return asset(self.root, ident)
        if status == "finished":
            return publish(self.root, ident)
        work = self.root / ("tmp-"+ident)
        start = perf_counter()
        try:
            work.mkdir()
            argv = list(map(str,prepare(work)))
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
        state, cost = ('failed' if code else 'finished'), int(kind in ('fly','solve'))
        if kind == 'fly':
            if not (work/'fly_started').is_file() or (work/'fly_started').read_bytes()!=b"started\n":
                state = 'unknown'
            elif not (work/'fly_completed').is_file() or (work/'fly_completed').read_bytes()!=b"completed\n":
                state = 'failed'
        if kind == "solve":
            log = (work/"process.log").read_bytes()
            if b"MSDESIGN_COMSOL_SOLVE_START" not in log:
                state = "unknown"
            elif b"MSDESIGN_COMSOL_COMPLETE" not in log:
                state = "failed"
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

    def reconcile(self, ident, *, started, evidence, complete=False):
        """人工核查日志和进程后补登。没有完成依据不得补发。"""
        if not evidence.strip() or (complete and not started):
            raise ValueError("需要原生证据")
        with transaction(self.root) as db:
            row = db.execute("SELECT kind,status FROM attempts WHERE id=?", (ident,)).fetchone()
            if not row or row['status'] not in ('running','reserved','failed','unknown'):
                raise ValueError(ident)
            db.execute("UPDATE attempts SET status=?,charge=?,evidence=? WHERE id=?",
                       ('finished' if complete else 'failed' if started else 'not_started',
                        int(started and row['kind'] in ('solve','fly')),evidence,ident))
        if complete:
            return publish(self.root,ident)
