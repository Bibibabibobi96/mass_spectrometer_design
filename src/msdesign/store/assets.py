"""Published trial directories are immutable. Verify mutable external inputs by content."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import shutil
import stat
from pathlib import Path
from time import perf_counter
from .index import attempt, has_index, read_index, transaction


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity(path):
    info = path.stat()
    if not info.st_size or not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise ValueError(f"Managed original empty or replaced {path}")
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
            raise ValueError(f"Input changed during calculation {path}")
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
                    raise ValueError(f"Frozen input changed {path}")
            elif fingerprint(path) != digest.lower():
                raise ValueError(f"Original does not match handoff digest {path}")
            else:
                pending[path] = digest.lower(), stamp
    if pending:
        _register(root, pending)


def _register(root, pending):
    with transaction(root) as db:
        for path, (reference, stamp) in pending.items():
            if identity(path) != stamp:
                raise ValueError(f"Original changed during handoff {path}")
            row = db.execute("SELECT digest,stamp FROM frozen_inputs WHERE path=?", (str(path),)).fetchone()
            if row is None:
                db.execute("INSERT INTO frozen_inputs VALUES(?,?,?)", (str(path), reference, json.dumps(stamp)))
            elif row["digest"] != reference or json.loads(row["stamp"]) != stamp:
                raise ValueError(f"Frozen input changed {path}")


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
                        raise ValueError(f"Unpublished or unbound revision {ident}")
                    if expected == "failed":
                        if row["starts"] != 1 or path.name not in json.loads(row["products"]):
                            raise ValueError(f"Missing independent save evidence {path}")
                        _verify(path.parent, row["products"])
                    elif json.loads(row["products"]).get(path.name) != identity(path):
                        raise ValueError(f"Original result changed or role mismatch {path}")
                    return f"managed:{directory}/{path.name}"
            frozen = db.execute("SELECT digest,stamp FROM frozen_inputs WHERE path=?", (str(path),)).fetchone()
        if frozen:
            if json.loads(frozen["stamp"]) != identity(path):
                raise ValueError(f"Frozen input changed {path}")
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
                raise ValueError("Working copy differs from original")
            with source.open("rb") as incoming, target.open("xb") as staged:
                shutil.copyfileobj(incoming, staged, 1024 * 1024)
        else:
            digest = sha256()
            with source.open("rb") as incoming, target.open("xb") as staged:
                while chunk := incoming.read(1024 * 1024):
                    digest.update(chunk)
                    staged.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("Working copy differs from original")
        if identity(source) != before:
            raise ValueError("Original changed while copying")
        # Record origin at the copy, before the native process can change its workspace.
        work = target.parent
        if self._root == work.parent and work.name.startswith("tmp-") and expected is not None:
            ident = work.name.removeprefix("tmp-")
            with transaction(self._root) as db:
                row = db.execute("SELECT copies FROM attempts WHERE id=? AND status='reserved'", (ident,)).fetchone()
                if not row:
                    raise ValueError("Working copy lacks reserved trial")
                records = json.loads(row["copies"] or "{}")
                if target.name in records:
                    raise ValueError("Copy already registered")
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
            raise ValueError(f"Copy unbound or changed {copy}")
        if receipt.startswith("managed:tmp-"):
            saved_output(root, source.parent.name.removeprefix("tmp-"), kind=producer)
        elif receipt.startswith("managed:"):
            asset(source.parent.parent, source.parent.name, kind=producer)
        expected = Inputs(root).identify(source)
    else:
        if receipt and receipt.startswith("managed:"):
            raise ValueError("Managed copy lacks publication record")
        if copy.samefile(source):
            raise ValueError("Copy must be independent of original")
        expected = fingerprint(source)
        observed = fingerprint(copy)
        if observed != expected:
            raise ValueError("Copy differs from specified original")
        if receipt is None:
            receipt = observed
    if receipt != expected:
        raise ValueError("Copy differs from specified original")
    return expected


def seal(work, products, copies=()):
    """Bind all required outputs before marking a process result finished."""
    if not products or len(set(products)) != len(products) or len(set(copies)) != len(copies):
        raise ValueError("Empty or duplicate artifact")
    names = dict.fromkeys((*products, *copies))
    if any(not name or Path(name).name != name or name == ".." or ":" in name or "\\" in name for name in names):
        raise ValueError("Artifact must be a filename inside trial directory")
    stamps = {name: identity(work/name) for name in names}
    records = {}
    if copies:
        staged = json.loads(attempt(work.parent, work.name.removeprefix("tmp-"))["copies"] or "{}")
        for name in copies:
            record = staged.get(name)
            if record and record["stamp"] != stamps[name]:
                if name not in products:
                    raise ValueError(f"Exact copy changed before publication {name}")
                record = None  # An adjusted output is no longer an exact copy.
            records[name] = record or dict(stamp=stamps[name])
    return dict(products=json.dumps({n: stamps[n] for n in products}), copies=json.dumps(records))


def _verify(path, products):
    if not products or not (stamps := json.loads(products)):
        raise ValueError(f"Unbound original {path.name}")
    if not path.is_dir():
        raise FileNotFoundError(path)
    if path.resolve() != path.absolute():
        raise ValueError(f"Invalid trial directory {path}")
    for name, expected in stamps.items():
        if identity(path/name) != expected:
            raise ValueError(f"Original result changed for {path.name} at {name}")


def asset(root, ident, *, kind=None):
    return published_asset(root, ident, kind=kind)[0]


def saved_output(root, ident, *, kind):
    """Verify only the independent files bound before a failed extraction."""
    row = attempt(root, ident)
    if row["kind"] != kind or row["status"] != "failed" or row["starts"] != 1:
        raise ValueError("Missing independent save evidence")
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
        raise ValueError("Actual action differs from prerequisite")
    path = root / ident
    _verify(path, row["products"] if "products" in row.keys() else None)
    return path, row


def bind_published(root, source_root, ident, *, kind):
    """Use a published generation from another batch. Never inherit its scratch copies or grant."""
    if not kind:
        raise ValueError("Cross-batch reuse requires prerequisite action")
    path, row = _published(Path(source_root).resolve(), ident, kind)
    if path.parent != Path(root).resolve():
        _register(root, {path/name: ("managed:" + (path/name).as_uri(), stamp)
                         for name, stamp in json.loads(row["products"]).items()})
    return path


def reconciled_inputs(evidence):
    """Only structured reconciliation records can supply missing input bindings."""
    if not evidence or not evidence.lstrip().startswith("{"):
        raise ValueError("Missing native input revision binding")
    paths = json.loads(evidence).get("dependencies")
    if not isinstance(paths, dict) or not paths:
        raise ValueError("Missing native input revision binding")
    return paths


def verify_inputs(expected, *, identify):
    """An optional file recorded as absent must still be absent."""
    for path, digest in expected.items():
        if (identify(path) if Path(path).is_file() else None) != digest:
            raise ValueError(f"Prerequisite input changed {path}")


def staging_directory(root, ident):
    return root / ("tmp-" + ident)


def publish(root, ident, kind):
    start = perf_counter()
    with transaction(root) as db:
        row = db.execute("SELECT status,products FROM attempts WHERE id=? AND kind=?", (ident, kind)).fetchone()
        if not row or row["status"] != "finished":
            raise ValueError("Missing completion evidence")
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
            db.execute("UPDATE attempts SET status='published', publish_s=? WHERE id=?", (perf_counter()-start, ident))
            return path
    raise failure


def preview_copies(root, attempts, *, cache_bytes=None, added_bytes=0, limit_bytes=None, target_bytes=None):
    """List working copies read-only and protect any without reference evidence."""
    root = Path(root).resolve()
    entries = []
    with read_index(root) as db:
        for ident in attempts:
            row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
            if not row or row["status"] != "published" or "copies" not in row.keys() or not row["copies"]:
                entries.append((ident, 0, "Protected unregistered or unpublished copy"))
                continue
            work = root / ident
            products = json.loads(row["products"])
            for name, record in json.loads(row["copies"]).items():
                stamp = record["stamp"] if isinstance(record, dict) else record
                path = work / name
                if work.resolve().parent != root or not path.is_file() or path.resolve() != path:
                    continue
                protected = name in products or not path.stat().st_size or identity(path) != stamp
                reason = "Protected original or identity changed" if protected else "Working copy requires source, usage and reference checks before cleanup"
                entries.append((str(path), path.stat().st_size, reason))
    excess = 0
    if limit_bytes is not None:
        if cache_bytes is None or target_bytes is None or not (0 <= target_bytes < limit_bytes) or min(cache_bytes, added_bytes) < 0:
            raise ValueError("Specify cache usage, growth and target below limit")
        if cache_bytes + added_bytes > limit_bytes:
            excess = cache_bytes + added_bytes - target_bytes
    return {"copies": entries, "soft_shortfall_bytes": excess}
