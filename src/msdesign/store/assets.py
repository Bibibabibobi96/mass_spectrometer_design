"""试次目录发布后不可原地改写。外部可变输入按内容确认。"""
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import shutil
import stat
from pathlib import Path
from .index import attempt, has_index, read_index, transaction


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity(path):
    info = path.stat()
    if not info.st_size or not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise ValueError(f"受管原件为空或已替换 {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def input_reader(identify):
    """Share one check per unchanged external input inside one calculation."""
    seen = {}

    def lookup(path):
        path = Path(path).resolve(strict=True)
        if path not in seen:
            seen[path] = identity(path), identify(path)
        stamp, digest = seen[path]
        if identity(path) != stamp:
            raise ValueError(f"同一计算内输入已变更 {path}")
        return digest

    return lookup


def bind_inputs(root, expected):
    pending = {}
    with read_index(root) as db:
        for file, digest in expected.items():
            path = Path(file).resolve(strict=True)
            stamp = identity(path)
            row = db.execute("SELECT digest,stamp FROM frozen_inputs WHERE path=?", (str(path),)).fetchone()
            if row:
                if row["digest"] != digest.lower() or json.loads(row["stamp"]) != stamp:
                    raise ValueError(f"冻结输入已变更 {path}")
            elif fingerprint(path) != digest.lower():
                raise ValueError(f"原件与交接摘要不符 {path}")
            else:
                pending[path] = digest.lower(), stamp
    if pending:
        _register(root, pending)


def _register(root, pending):
    with transaction(root) as db:
        for path, (reference, stamp) in pending.items():
            if identity(path) != stamp:
                raise ValueError(f"交接期间原件已变更 {path}")
            row = db.execute("SELECT digest,stamp FROM frozen_inputs WHERE path=?", (str(path),)).fetchone()
            if row is None:
                db.execute("INSERT INTO frozen_inputs VALUES(?,?,?)", (str(path), reference, json.dumps(stamp)))
            elif row["digest"] != reference or json.loads(row["stamp"]) != stamp:
                raise ValueError(f"冻结输入已变更 {path}")


@dataclass(frozen=True, slots=True)
class Inputs:
    """Identify or stage an input. Only the owner of the ledger can register frozen inputs."""
    _root: Path | None = None

    def identify(self, file):
        path = Path(file).resolve(strict=True)
        return self._bound(path) or fingerprint(path)

    def _bound(self, path):
        if self._root is None:
            return None
        with read_index(self._root) as db:
            if path.parent.parent == self._root:
                directory = path.parent.name
                ident = directory.removeprefix("tmp-")
                row = db.execute("SELECT products,status,starts FROM attempts WHERE id=?", (ident,)).fetchone()
                if row:
                    expected = "failed" if directory != ident else "published"
                    if row["status"] != expected or not row["products"]:
                        raise ValueError(f"代次未发布或未绑定 {ident}")
                    if expected == "failed":
                        if row["starts"] != 1 or path.name not in json.loads(row["products"]):
                            raise ValueError(f"缺少独立保存依据 {path}")
                        _verify(path.parent, row["products"])
                    elif json.loads(row["products"]).get(path.name) != identity(path):
                        raise ValueError(f"原始结果已变更或角色不符 {path}")
                    return f"managed:{directory}/{path.name}"
            frozen = db.execute("SELECT digest,stamp FROM frozen_inputs WHERE path=?", (str(path),)).fetchone()
        if frozen:
            if json.loads(frozen["stamp"]) != identity(path):
                raise ValueError(f"冻结输入已变更 {path}")
            return frozen["digest"]
        return None

    def stage_copy(self, source, target, *, expected=None):
        """Check a mutable input during the copy. A confirmed immutable input needs only its stamp."""
        source = Path(source).resolve(strict=True)
        target = Path(target).absolute()
        before = identity(source)
        bound = self._bound(source)
        if bound is not None or expected is None:
            if expected is not None and bound != expected:
                raise ValueError("工作副本与指定原件不符")
            with source.open("rb") as incoming, target.open("xb") as staged:
                shutil.copyfileobj(incoming, staged, 1024 * 1024)
        else:
            digest = sha256()
            with source.open("rb") as incoming, target.open("xb") as staged:
                while chunk := incoming.read(1024 * 1024):
                    digest.update(chunk)
                    staged.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("工作副本与指定原件不符")
        if identity(source) != before:
            raise ValueError("制作工作副本期间原件已变更")
        # Record origin at the copy, before the native process can change its workspace.
        work = target.parent
        if self._root == work.parent and work.name.startswith("tmp-") and expected is not None:
            ident = work.name.removeprefix("tmp-")
            with transaction(self._root) as db:
                row = db.execute("SELECT copies FROM attempts WHERE id=? AND status='reserved'", (ident,)).fetchone()
                if not row:
                    raise ValueError("工作副本缺少预留试次")
                records = json.loads(row["copies"] or "{}")
                if target.name in records:
                    raise ValueError("副本已登记")
                records[target.name] = dict(source=str(source), receipt=expected, stamp=identity(target))
                db.execute("UPDATE attempts SET copies=? WHERE id=?", (json.dumps(records), ident))


def verify_copy(source, copy, receipt, *, producer, consumer):
    """Verify two exact generations or independently check an external digest."""
    source, copy = Path(source).absolute(), Path(copy).absolute()
    root = copy.parent.parent
    if has_index(root):
        _, row = _published(root, copy.parent.name, consumer)
        record = json.loads(row["copies"] or "{}").get(copy.name)
        if (not isinstance(record, dict) or record.get("source") != str(source)
                or not isinstance(receipt, str) or not receipt or record.get("receipt") != receipt
                or copy.parent.resolve() != copy.parent or copy.is_symlink()
                or copy.exists() and identity(copy) != record["stamp"]):
            raise ValueError(f"副本未绑定到指定原件或已改变 {copy}")
        if receipt.startswith("managed:tmp-"):
            saved_output(root, source.parent.name.removeprefix("tmp-"), kind=producer)
        elif receipt.startswith("managed:"):
            asset(source.parent.parent, source.parent.name, kind=producer)
        expected = Inputs(root).identify(source)
    else:
        if receipt and receipt.startswith("managed:"):
            raise ValueError("受管副本缺少发布记录")
        if copy.samefile(source):
            raise ValueError("副本与原件须相互独立")
        expected = fingerprint(source)
        observed = fingerprint(copy)
        if observed != expected:
            raise ValueError("副本与指定原件不符")
        if receipt is None:
            receipt = observed
    if receipt != expected:
        raise ValueError("副本与指定原件不符")
    return expected


def seal(work, products, copies=()):
    """Bind all required outputs before marking a process result finished."""
    if not products or len(set(products)) != len(products) or len(set(copies)) != len(copies):
        raise ValueError("产物为空或重复")
    names = dict.fromkeys((*products, *copies))
    if any(not name or Path(name).name != name or name == ".." or ":" in name or "\\" in name for name in names):
        raise ValueError("产物必须是试次目录内的文件名")
    stamps = {name: identity(work/name) for name in names}
    records = {}
    if copies:
        staged = json.loads(attempt(work.parent, work.name.removeprefix("tmp-"))["copies"] or "{}")
        for name in copies:
            record = staged.get(name)
            if record and record["stamp"] != stamps[name]:
                if name not in products:
                    raise ValueError(f"原样副本在发布前已变化 {name}")
                record = None  # An adjusted output is no longer an exact copy.
            records[name] = record or dict(stamp=stamps[name])
    return dict(products=json.dumps({n: stamps[n] for n in products}), copies=json.dumps(records))


def _verify(path, products):
    if not products or not (stamps := json.loads(products)):
        raise ValueError(f"{path.name} 未绑定原件")
    if not path.is_dir():
        raise FileNotFoundError(path)
    if path.resolve() != path.absolute():
        raise ValueError(f"试次目录异常 {path}")
    for name, expected in stamps.items():
        if identity(path/name) != expected:
            raise ValueError(f"{path.name} 原始结果已变更 {name}")


def asset(root, ident, *, kind=None):
    return published_asset(root, ident, kind=kind)[0]


def saved_output(root, ident, *, kind):
    """Verify only the independent files bound before a failed extraction."""
    row = attempt(root, ident)
    if row["kind"] != kind or row["status"] != "failed" or row["starts"] != 1:
        raise ValueError("缺少独立保存依据")
    work = staging_directory(Path(root), ident)
    _verify(work, row["products"])
    return work


def published_asset(root, ident, *, kind=None):
    """Verify one exact attempt and return its path and recorded reconciliation evidence."""
    path, row = _published(root, ident, kind)
    return path, row["evidence"]


def _published(root, ident, kind):
    row = attempt(root, ident)
    if row["status"] != "published":
        raise FileNotFoundError(ident)
    if kind and kind != row["kind"]:
        raise ValueError("实际动作与所需前置不符")
    path = root / ident
    _verify(path, row["products"] if "products" in row.keys() else None)
    return path, row


def bind_published(root, source_root, ident, *, kind):
    """Use a published generation from another batch. Never inherit its scratch copies or grant."""
    if not kind:
        raise ValueError("跨批复用须指定前置动作")
    path, row = _published(Path(source_root).resolve(), ident, kind)
    if path.parent != Path(root).resolve():
        _register(root, {path/name: ("managed:" + (path/name).as_uri(), stamp)
                         for name, stamp in json.loads(row["products"]).items()})
    return path


def reconciled_inputs(evidence):
    """Only structured reconciliation records can supply missing input bindings."""
    if not evidence or not evidence.lstrip().startswith("{"):
        raise ValueError("缺少该代原生输入绑定")
    paths = json.loads(evidence).get("dependencies")
    if not isinstance(paths, dict) or not paths:
        raise ValueError("缺少该代原生输入绑定")
    return paths


def verify_inputs(expected, *, identify):
    """An optional file recorded as absent must still be absent."""
    for path, digest in expected.items():
        if (identify(path) if Path(path).is_file() else None) != digest:
            raise ValueError(f"前置输入已变更 {path}")


def staging_directory(root, ident):
    return root / ("tmp-" + ident)


def publish(root, ident, kind):
    with transaction(root) as db:
        row = db.execute("SELECT status,products FROM attempts WHERE id=? AND kind=?", (ident, kind)).fetchone()
        if not row or row["status"] != "finished":
            raise ValueError("缺少完成证据")
        path, work = root / ident, staging_directory(root, ident)
        try:
            if work.exists() and path.exists():
                raise FileExistsError(path)
            _verify(work if work.exists() else path, row["products"])
        except (OSError, ValueError) as exc:
            db.execute("UPDATE attempts SET status='failed' WHERE id=?", (ident,))
            failure = exc
        else:
            if work.exists():
                work.rename(path)
            db.execute("UPDATE attempts SET status='published' WHERE id=?", (ident,))
            return path
    raise failure


def preview_copies(root, attempts, *, cache_bytes=None, added_bytes=0, limit_bytes=None, target_bytes=None):
    """只读列举指定试次内的工作副本。没有引用证明的一律保护。"""
    root = Path(root).resolve()
    entries = []
    with read_index(root) as db:
        for ident in attempts:
            row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
            if not row or row["status"] != "published" or "copies" not in row.keys() or not row["copies"]:
                entries.append((ident, 0, "副本未登记或未发布，保护"))
                continue
            work = root / ident
            products = json.loads(row["products"])
            for name, record in json.loads(row["copies"]).items():
                stamp = record["stamp"] if isinstance(record, dict) else record
                path = work / name
                if work.resolve().parent != root or not path.is_file() or path.resolve() != path:
                    continue
                protected = name in products or not path.stat().st_size or identity(path) != stamp
                reason = "受保护，原件或身份已变更" if protected else "工作副本，清理前仍需确认原件、占用及引用"
                entries.append((str(path), path.stat().st_size, reason))
    excess = 0
    if limit_bytes is not None:
        if cache_bytes is None or target_bytes is None or not (0 <= target_bytes < limit_bytes) or min(cache_bytes, added_bytes) < 0:
            raise ValueError("需给出缓存用量、增量和低于上限的回落目标")
        if cache_bytes + added_bytes > limit_bytes:
            excess = cache_bytes + added_bytes - target_bytes
    return {"copies": entries, "soft_shortfall_bytes": excess}
