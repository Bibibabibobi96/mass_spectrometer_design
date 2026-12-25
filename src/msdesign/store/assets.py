"""Published trial directories are immutable. Verify mutable external inputs by content."""
import ctypes as c
from ctypes.wintypes import HANDLE
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
import shutil
import stat
from pathlib import Path
from time import perf_counter
from .index import _withdrawn, attempt, encode, has_index, origin, read_index, transaction
from .locations import batch_of, directory, _component


if os.name == "nt":
    _api = c.WinDLL("kernel32", use_last_error=True)
    _api.CreateFileW.restype = HANDLE


def _check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())


def _open(stack, path, access, share, *, directory=False):
    flags = 0x00200000 | (0x02000000 if directory else 0)  # Open the reparse point itself.
    value = _api.CreateFileW(str(path), access, share, None, 3, flags, None)
    _check(value != HANDLE(-1).value)
    handle = HANDLE(value)
    stack.callback(_api.CloseHandle, handle)
    return handle


def protect_inputs(stack, paths):
    """A reader holds the actual input until its final check, including native subprocess lifetimes."""
    if os.name == "nt":
        for path in paths:
            _open(stack, path, 0x80000000, 1)  # GENERIC_READ, FILE_SHARE_READ


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def copy_digest(incoming, target, *, limit, progress=None):
    """One bounded stream for an immutable copy and its source digest."""
    digest, total = sha256(), 0
    while block := incoming.read(1024 * 1024):
        total += len(block)
        if total > limit or target.write(block) != len(block):
            raise ValueError("Unexpected copy length")
        digest.update(block)
        if progress:
            progress(total)
    if total != limit:
        raise ValueError("Incomplete copy")
    return digest.hexdigest()


def file_info(path):
    return _file_info(path, path.stat(follow_symlinks=False))


def _file_info(path, info):
    if not info.st_size or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Managed original empty or replaced {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns], info.st_nlink


def identity(path):
    return file_info(path)[0]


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


def _require_external(path):
    if path.parent.parent.name in ("work", "results") and has_index(path.parents[2]):
        raise ValueError("Use a protected batch binding for a managed input")


def bind_inputs(root, expected):
    pending = {}
    with read_index(root) as db:
        for file, digest in expected.items():
            path = Path(file).resolve(strict=True)
            _require_external(path)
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


def _register(root, pending, *, binding=None):
    with transaction(root) as db:
        if binding is not None:
            if binding.owner != origin(db):
                raise ValueError("Consuming batch changed during handoff")
            db.execute("CREATE TABLE IF NOT EXISTS bindings(requirement TEXT PRIMARY KEY, retired INTEGER)")
            db.execute("""INSERT INTO bindings VALUES(?,0)
                ON CONFLICT(requirement) DO UPDATE SET retired=0 WHERE retired""", (encode(binding),))
        for path, (reference, stamp) in pending.items():
            if identity(path) != stamp:
                raise ValueError(f"Original changed during handoff {path}")
            row = db.execute("SELECT digest,stamp FROM frozen_inputs WHERE path=?", (str(path),)).fetchone()
            if row is None:
                db.execute("INSERT INTO frozen_inputs(path,digest,stamp) VALUES(?,?,?)", (str(path), reference, json.dumps(stamp)))
            elif row["digest"] != reference or json.loads(row["stamp"]) != stamp:
                raise ValueError(f"Frozen input changed {path}")
            else:
                db.execute("UPDATE frozen_inputs SET retired=0 WHERE path=? AND retired", (str(path),))


@dataclass(frozen=True, slots=True)
class Inputs:
    """Identify or stage an input. Only the owner of the ledger can register frozen inputs."""
    _root: Path | None = None

    def identify(self, file):
        path = Path(file).resolve(strict=True)
        return self._bound(path) or fingerprint(path)

    @staticmethod
    def production(file, identity):
        """Compare receipts already obtained by identify, without reopening the files."""
        prefix, _, name = identity.rpartition("/")
        return prefix if prefix.startswith("managed:") and name == Path(file).name else None

    def _bound(self, path):
        if self._root is None:
            _require_external(path)
            return None
        with read_index(self._root) as db:
            historical = path.parent.parent == self._root and origin(db) is None
            if historical or path.parent.parent in (self._root/"work", self._root/"results"):
                ident = path.parent.name.removeprefix("tmp-") if historical else path.parent.name
                row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
                if row:
                    expected = "failed" if path.parent == directory(self._root, ident, published=False,
                                                                   historical=historical) else "published"
                    if row["status"] != expected or not row["products"]:
                        raise ValueError(f"Unpublished or unbound revision {ident}")
                    if _withdrawn(db, ident, path):
                        raise FileNotFoundError("Withdrawn input requires confirmed recovery")
                    if expected == "failed":
                        if not _saved(row) or path.name not in json.loads(row["products"]):
                            raise ValueError(f"Missing independent save evidence {path}")
                        _verify(path.parent, row["products"])
                    elif json.loads(row["products"]).get(path.name) != identity(path):
                        raise ValueError(f"Original result changed or role mismatch {path}")
                    if historical:
                        return f"managed:{path.parent.name}/{path.name}"
                    return receipt(origin(db), ident, path.name)
            frozen = db.execute("SELECT * FROM frozen_inputs WHERE path=?", (str(path),)).fetchone()
        if frozen:
            if "retired" in frozen.keys() and frozen["retired"]:
                raise ValueError("Retired prerequisite")
            if json.loads(frozen["stamp"]) != identity(path):
                raise ValueError(f"Frozen input changed {path}")
            return frozen["digest"]
        _require_external(path)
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
            with source.open("rb") as incoming, target.open("xb") as staged:
                digest = copy_digest(incoming, staged, limit=before[2])
            if digest != expected:
                raise ValueError("Working copy differs from original")
        if identity(source) != before:
            raise ValueError("Original changed while copying")
        # Record origin at the copy, before the native process can change its workspace.
        work = target.parent
        if self._root and work.parent == self._root/"work" and expected is not None:
            ident = work.name
            with transaction(self._root) as db:
                row = db.execute("SELECT copies FROM attempts WHERE id=? AND status='reserved'", (ident,)).fetchone()
                if not row:
                    raise ValueError("Working copy lacks reserved trial")
                records = json.loads(row["copies"] or "{}")
                if target.name in records:
                    raise ValueError("Copy already registered")
                records[target.name] = dict(source=str(source), receipt=expected, stamp=identity(target))
                db.execute("UPDATE attempts SET copies=? WHERE id=?", (json.dumps(records), ident))


def receipt(batch, ident, name):
    return f"managed:{batch}/{ident}/{name}"


def verify_copy(source, copy, receipt, *, producer, consumer, direct=False):
    """Verify two exact generations or independently check an external digest."""
    source, copy = Path(source).absolute(), Path(copy).absolute()
    root = batch_of(copy.parent)
    if has_index(root):
        directory, row, products = _published(root, copy.parent.name, consumer)
        record = json.loads(row["copies"] or "{}").get(copy.name)
        if direct:
            if (copy.parent != directory or record is not None or copy.exists() or not str(receipt).startswith("managed:")
                    or [str(source), receipt] not in json.loads(row["inputs"])):
                raise ValueError("Missing or inconsistent protected input")
        elif (copy.parent != directory or not isinstance(record, dict) or record.get("source") != str(source)
                or not isinstance(receipt, str) or not receipt or record.get("receipt") != receipt
                or not (stamp := record.get("stamp", products.get(copy.name)))):
            raise ValueError(f"Copy unbound or changed {copy}")
        elif copy.name in products:
            if stamp != products[copy.name]:
                raise ValueError(f"Conflicting copy registration {copy}")
        elif copy.is_symlink() or copy.exists() and identity(copy) != stamp:
            raise ValueError(f"Copy unbound or changed {copy}")
        if receipt.startswith("managed:"):
            owner = batch_of(source.parent)
            if source.parent.parent == owner/"work" or source.parent.name.startswith("tmp-"):
                saved_output(owner, source.parent.name.removeprefix("tmp-"), kind=producer)
            else:
                asset(owner, source.parent.name, kind=producer)
        expected = Inputs(root).identify(source)
    else:
        if direct or receipt and receipt.startswith("managed:"):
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


def seal(work, products, copies=(), outputs=()):
    """Bind all required outputs before marking a process result finished."""
    if not products or len(set(products)) != len(products) or len(set(copies)) != len(copies):
        raise ValueError("Empty or duplicate artifact")
    names = dict.fromkeys((*products, *copies))
    stamps = {name: identity(work/_component(name)) for name in names}
    check_outputs(products, outputs)
    records = {}
    if copies:
        staged = json.loads(attempt(batch_of(work), work.name)["copies"] or "{}")
        for name in copies:
            record = staged.get(name, {})
            if record and record.pop("stamp") != stamps[name]:
                if name not in products:
                    raise ValueError(f"Exact copy changed before publication {name}")
                record = dict(adjusted_from=record["receipt"])
            if name not in products:
                record["stamp"] = stamps[name]
            records[name] = record
    return dict(products=encode({n: stamps[n] for n in products}), copies=encode(records), outputs=encode(outputs))


def check_outputs(products, outputs):
    seen = set()
    grouped = {}
    available = set(products)
    for output, member, files in outputs:
        if (not isinstance(output, str) or not output.strip() or output == "native"
                or member is not None and (not isinstance(member, str) or not member.strip())
                or (output, member) in seen or grouped.setdefault(output, member is not None) != (member is not None)
                or not files or not set(files) <= available or len(set(files)) != len(files)):
            raise ValueError("Invalid output or unbound result member")
        seen.add((output, member))


def _verify(path, products):
    if not products or not (stamps := json.loads(products)):
        raise ValueError(f"Unbound original {path.name}")
    if not path.is_dir():
        raise FileNotFoundError(path)
    if path.resolve() != path.absolute():
        raise ValueError(f"Invalid trial directory {path}")
    for name, expected in stamps.items():
        if identity(path/_component(name)) != expected:
            raise ValueError(f"Original result changed for {path.name} at {name}")
    return stamps


def asset(root, ident, *, kind=None):
    return published_asset(root, ident, kind=kind)[0]


def _saved(row):
    if row["status"] != "failed" or row["starts"] != 1 or not row["products"]:
        return False
    if "outputs" not in row.keys():
        return True
    return any(k == "saved" and m is None and set(files) == set(json.loads(row["products"]))
               for k, m, files in json.loads(row["outputs"] or "[]"))


def saved_output(root, ident, *, kind):
    """Verify only the independent files bound before a failed extraction."""
    row = attempt(root, ident, require_products=True)
    if row["kind"] != kind or not _saved(row):
        raise ValueError("Missing independent save evidence")
    work = directory(root, ident, published=False, historical="outputs" not in row.keys())
    _verify(work, row["products"])
    return work


def published_asset(root, ident, *, kind=None):
    """Verify one exact attempt and return its path and recorded reconciliation evidence."""
    path, row, _ = _published(root, ident, kind)
    return path, row["evidence"]


def _published(root, ident, kind):
    row = attempt(root, ident, require_products=True)
    if row["status"] != "published":
        raise FileNotFoundError(ident)
    if kind and kind != row["kind"]:
        raise ValueError("Actual action differs from prerequisite")
    path = directory(root, ident, published=True, historical="outputs" not in row.keys())
    products = _verify(path, row["products"] if "products" in row.keys() else None)
    return path, row, products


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
    return directory(root, ident, published=False)


def publish(root, ident, kind):
    start = perf_counter()
    with transaction(root) as db:
        row = db.execute("SELECT status,products FROM attempts WHERE id=? AND kind=?", (ident, kind)).fetchone()
        if not row or row["status"] != "finished":
            raise ValueError("Missing completion evidence")
        path, work = directory(root, ident, published=True), staging_directory(root, ident)
        try:
            path.parent.mkdir(exist_ok=True)
            if path.parent.resolve() != path.parent:
                raise ValueError("Linked results directory")
            if work.exists() and path.exists():
                raise FileExistsError(path)
            _verify(work if work.exists() else path, row["products"])
        except (FileNotFoundError, ValueError) as exc:
            db.execute("UPDATE attempts SET status='failed' WHERE id=?", (ident,))
            failure = exc
        else:
            if work.exists():
                work.rename(path)
            db.execute("UPDATE attempts SET status='published', publish_s=? WHERE id=?", (perf_counter()-start, ident))
            return path
    raise failure
