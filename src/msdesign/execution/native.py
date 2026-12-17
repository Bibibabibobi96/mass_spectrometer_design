"""串行原生调用。失败和状态不明均保留原工作目录。"""
from pathlib import Path
from time import perf_counter
import json
import shutil
import os
import subprocess
from ..store.index import initialize, read_index, reserve, transaction
from ..store.assets import asset, publish, fingerprint, identity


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
            if (code and not flies and not marker.exists() and not (work/"trajectory.csv").exists()
                    and any(line.startswith(b"lua: IOB file loading failed:") for line in log)):
                return "failed", 0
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
    def __init__(self, root, *, simion=None, limits=None, reserved=None, keep_free=None):
        self.root = Path(root).resolve()
        self.simion = Path(simion) if simion else None
        initialize(self.root, limits)

        self.reserved, self.keep_free = reserved, keep_free
        with read_index(self.root) as db:
            self._frozen = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='frozen_inputs'").fetchone():
                self._frozen = {Path(p): (digest, json.loads(stamp)) for p, digest, stamp
                                in db.execute("SELECT path,digest,stamp FROM frozen_inputs")}

    def bind_snapshot(self, expected):
        """显式接收已冻结的外部原件与独立 SHA-256。只在首次交接逐个确认。"""
        for file, digest in expected.items():
            path = Path(file).resolve(strict=True)
            stamp = identity(path)
            if path in self._frozen:
                if self._frozen[path] != (digest.lower(), stamp):
                    raise ValueError(f"冻结输入已变更 {path}")
                continue
            if fingerprint(path) != digest.lower() or identity(path) != stamp:
                raise ValueError(f"原件与交接摘要不符 {path}")
            with transaction(self.root) as db:
                db.execute("CREATE TABLE IF NOT EXISTS frozen_inputs(path TEXT PRIMARY KEY,digest TEXT,stamp TEXT)")
                db.execute("INSERT INTO frozen_inputs VALUES(?,?,?)", (str(path), digest.lower(), json.dumps(stamp)))
            self._frozen[path] = (digest.lower(), stamp)

    def fingerprint(self, file):
        path = Path(file).resolve(strict=True)
        if path in self._frozen:
            digest, stamp = self._frozen[path]
            if identity(path) != stamp:
                raise ValueError(f"冻结输入已变更 {path}")
            return digest
        if path.parent.parent == self.root:
            ident = path.parent.name
            with read_index(self.root) as db:
                row = db.execute("SELECT products,status FROM attempts WHERE id=?", (ident,)).fetchone()
            if row:
                if row["status"] != "published" or not row["products"]:
                    raise ValueError(f"代次未发布或未绑定 {ident}")
                if json.loads(row["products"]).get(path.name) != identity(path):
                    raise ValueError(f"原始结果已变更或角色不符 {path}")
                return f"managed:{ident}/{path.name}"
        return fingerprint(path)

    def check_space(self, space):
        for volume in space_preview(space, reserved=self.reserved, keep_free=self.keep_free):
            if volume["shortfall"]:
                raise OSError(f"可用空间不足 {volume}")

    def native(self, kind, key, prepare, *, fresh=False, upstream=None, validate=None,
               on_reserve=None, space=None):
        ident, status = reserve(self.root, kind, key, fresh, upstream, on_reserve)
        if status == "published":
            return asset(self.root, ident)
        if status == "finished":
            return publish(self.root, ident)
        work = self.root / ("tmp-"+ident)
        start = perf_counter()
        try:
            if space:
                self.check_space(space)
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
