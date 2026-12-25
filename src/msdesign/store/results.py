"""Look up recorded outputs without reading their contents or deciding scientific fitness."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from typing import NamedTuple

from .assets import _register, _saved, check_outputs, identity, receipt
from .index import _writer, batch_id, decode, encode, has_index, origin, read_index, transaction
from .locations import _component, batch_of, directory


class Reference(NamedTuple):
    batch: str
    producer: str
    output: str = "native"
    member: str | None = None


class Protection(NamedTuple):
    result: Reference
    owner: str
    purpose: str
    basis: str
    reason: str = "required"


@dataclass(frozen=True, slots=True)
class File:
    path: Path
    stamp: tuple
    status: str
    product: bool
    copy: bool
    source: str | None
    receipt: str | None
    adjusted_from: str | None
    protections: tuple[Protection, ...]
    users: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Record:
    batch: str | None
    producer: str
    kind: str
    state: str
    method: str | None
    upstream: str | None
    sources: tuple
    outputs: tuple
    files: tuple[File, ...]
    authoritative: bool

    @property
    def affected(self):
        """Requirements with missing or suspect physical support, distinct from pending verification."""
        return tuple(dict.fromkeys(p for f in self.files if f.status in ("missing", "conflict")
                                   for p in f.protections))


def _names(outputs, ref):
    names = dict.fromkeys(n for k, m, files in outputs if k == ref.output
                         and (ref.member is None or ref.member == m) for n in files)
    if not names:
        raise KeyError(ref)
    return tuple(names)


def _status(path, stamp, authoritative):
    try:
        if path.resolve() != path:
            return "conflict"
        actual = identity(path)
    except FileNotFoundError:
        return "missing"
    except (OSError, RuntimeError):
        return "unverified"
    except ValueError:
        return "conflict"
    if not authoritative:
        return "unverified" if actual[2] == stamp[2] else "conflict"
    return "verified" if tuple(actual) == stamp else "conflict"


def _users(db):
    active = {}
    for job, inputs, copies in db.execute("""SELECT id,inputs,copies FROM attempts
            WHERE status IN ('reserved','running','unknown','finished')"""):
        staged = json.loads(copies or "{}").values()
        paths = {p for p, value in decode(inputs) if value is not None}
        paths.update(r["source"] for r in staged if "source" in r)
        for path in paths:
            active.setdefault(Path(path), set()).add(job)
    return active


def _holds(db, ident, products, outputs):
    holds = {}
    for raw, in db.execute("SELECT requirement FROM protections WHERE producer=?", (ident,)):
        target, *terms = decode(raw)
        claim = Protection(Reference(*target), *terms)
        names = products if claim.result.output == "native" else _names(outputs, claim.result)
        for n in names:
            holds.setdefault(n, []).append(claim)
    return holds


def _inspect(db, root, items, verify):
    batch = origin(db)
    trials = db.execute("SELECT 1 FROM sqlite_master WHERE name='attempts'").fetchone()
    authority = bool(batch and db.execute("SELECT writer FROM batch").fetchone()[0] == _writer(root))
    active = _users(db) if batch and trials else {}
    for item in dict.fromkeys(items):
        ref = item if isinstance(item, Reference) else None
        ident = ref.producer if ref else item
        if ref and (not batch or ref.batch != batch):
            raise ValueError("Foreign or unidentified result")
        if not isinstance(ident, str) or not ident:
            raise ValueError("Specify one producer or result")
        row = trials and db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
        if row:
            data = dict(row)
            state, kind = row["status"], row["kind"]
            path = directory(root, ident, published=state == "published", historical=not batch)
            if state == "finished" and verify and not path.exists():
                path = directory(root, ident, published=True, historical=not batch)
            method, upstream = data.get("method"), data.get("upstream")
            sources = decode(data.get("inputs") or "[]")
        elif batch and (row := db.execute("SELECT * FROM records WHERE id=?", (ident,)).fetchone()):
            data, path = dict(row), root
            state, kind, method, upstream = "recorded", "record", row["basis"], None
            sources = tuple(Reference(*s) for s in decode(row["sources"]))
        else:
            if ref:
                raise KeyError(ident)
            yield Record(batch, ident, "unknown", "unrecorded", None, None, (), (), (), authority)
            continue
        products = json.loads(data.get("products") or "{}")
        copies = json.loads(data.get("copies") or "{}")
        outputs = decode(data.get("outputs") or "[]")
        if ref:
            if ref.output == "native" and ref.member is None and state == "published":
                selected = products
            elif state in ("published", "recorded") or (ref.output == "saved" and _saved(data)):
                selected = _names(outputs, ref)
            else:
                raise ValueError("Result was not published or independently saved")
        else:
            selected = dict.fromkeys((*products, *copies))
        holds = _holds(db, ident, products, outputs) if batch else {}
        files = []
        for n in selected:
            entry = copies.get(n, {})
            if not isinstance(entry, dict):
                entry = {"stamp": entry}
            stamp = tuple(products.get(n) or entry["stamp"])
            local = Path(n)
            if path != root:
                _component(n)
            elif local.anchor or ".." in local.parts:
                raise ValueError("File outside record")
            file = path / local
            status = _status(file, stamp, authority or not batch) if verify else "unverified"
            if entry.get("stamp") and tuple(entry["stamp"]) != stamp:
                status = "conflict"
            files.append(File(file, stamp, status, n in products, n in copies, entry.get("source"),
                              entry.get("receipt"), entry.get("adjusted_from"), tuple(holds.get(n, ())),
                              tuple(sorted(active.get(file, ())))))
        yield Record(batch, ident, kind, state, method, upstream, sources, outputs, tuple(files), authority)


def inventory(root, items, *, verify=False):
    """Read explicit trial IDs or scoped references. Verification checks only selected file stamps."""
    if isinstance(items, (str, Reference)):
        raise TypeError("List individual producers or references")
    root = Path(root).resolve()
    with read_index(root) as db:
        return tuple(_inspect(db, root, items, verify))


class Size(NamedTuple):
    referenced_bytes: int
    verified_bytes: int
    unresolved: tuple[Path, ...]
    by_volume: tuple[tuple[int, int], ...]
    unaccounted: tuple[tuple[str | None, str], ...]


def usage(records):
    """Sum selected logical references and the verified physical union by file identity."""
    seen, volumes, unresolved, unaccounted = set(), {}, {}, []
    referenced = 0
    for record in records:
        if not record.files:
            unaccounted.append((record.batch, record.producer))
        for file in record.files:
            device, inode, size = file.stamp[:3]
            referenced += size
            if file.status != "verified" or not inode:
                unresolved[file.path] = None
            elif (device, inode) not in seen:
                volumes[device] = volumes.get(device, 0) + size
                seen.add((device, inode))
    return Size(referenced, sum(volumes.values()), tuple(unresolved), tuple(sorted(volumes.items())), tuple(unaccounted))


@contextmanager
def access(root, result):
    """Hold a short shared index snapshot while reading selected evidence, with no durable write."""
    with read_index(root) as db:
        record = _verified(db, root, result)
        yield tuple(file.path for file in record.files)


def _verified(db, root, result):
    if not isinstance(result, Reference):
        raise TypeError("Specify a stable result reference")
    record, = _inspect(db, Path(root).resolve(), (result,), True)
    if not record.files or any(file.status != "verified" for file in record.files):
        raise ValueError("Missing or unverified result evidence")
    return record


def verify_extraction(work, version, folder, output):
    """A valid pair of tables is not necessarily the pair published by this trial."""
    root = batch_of(work)
    if not has_index(root):
        return
    with read_index(root) as db:
        if batch := origin(db):
            record = _verified(db, root, Reference(batch, version, output))
            if (len(record.sources) != 1 or record.sources[0][:2] != (batch, work.name)
                    or any(f.path.parent != folder.absolute() for f in record.files)):
                raise ValueError("Extraction differs from its registered source")


def extraction_source(work, output):
    """Distinguish a managed publication from independent, unindexed input."""
    work = Path(work).resolve()
    root = batch_of(work)
    if not has_index(root):
        return root, None
    with read_index(root) as db:
        batch = origin(db)
        if (not batch or work != directory(root, work.name, published=True)
                or db.execute("SELECT writer FROM batch").fetchone()[0] != _writer(root)):
            raise ValueError("Use a published production at its writable origin")
        row = db.execute("SELECT outputs FROM attempts WHERE id=? AND status='published'", (work.name,)).fetchone()
        if not row:
            raise ValueError("Missing source publication")
        if not any(k == output for k, *_ in decode(row[0])):
            output = "native"
        source = Reference(batch, work.name, output)
        _verified(db, root, source)
    return root, source


def record_result(root, producer, outputs, *, basis, sources):
    """Bind an existing independent production, e.g. a paired observation, exactly once."""
    root = Path(root).resolve(strict=True)
    outputs = tuple((k, m, tuple((root / f).relative_to(root).as_posix() for f in files)) for k, m, files in outputs)
    sources = tuple(sources)
    if (not isinstance(producer, str) or not producer.strip() or not isinstance(basis, str) or not basis.strip()
            or not outputs or not all(isinstance(s, Reference) and s.batch and s.producer for s in sources)):
        raise ValueError("Specify the production, basis and direct sources")
    names = dict.fromkeys(n for _, _, files in outputs for n in files)
    check_outputs(names, outputs)
    with transaction(root, create=True) as db:
        batch = origin(db)
        local = [s for s in sources if s.batch == batch]
        if local:
            # Only earlier, registered results may be direct local sources.
            tuple(_inspect(db, root, local, False))
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='attempts'").fetchone():
            if db.execute("SELECT 1 FROM attempts WHERE id=?", (producer,)).fetchone():
                raise ValueError("Use the original production")
        products = {}
        for name in names:
            path = root / name
            if (not Path(name).parts or ".." in Path(name).parts or path.resolve() != path
                    or path.name == "index.sqlite" or Path(name).parts[0] == "work"):
                raise ValueError("Expected a local, immutable result file")
            products[name] = identity(path)
        db.execute("INSERT INTO records VALUES(?,?,?,?,?)",
                   (producer, encode(products), encode(outputs), encode(sources), basis))
    return tuple(Reference(batch, producer, k, m) for k, m, _ in outputs)


def derived(root, source):
    """Direct independent productions in this batch only, queried on demand."""
    with read_index(root) as db:
        if not origin(db):
            raise ValueError("Historical results have no registered source links")
        return tuple(k for k, sources in db.execute("SELECT id,sources FROM records") if source in decode(sources))


def protect(root, claim):
    """One producer-side requirement per exact owner, purpose, reason, scope and basis."""
    if (not all(isinstance(v, str) and v.strip() for v in claim[1:])
            or claim.reason not in ("required", "original", "reuse", "temporary", "lock", "use")):
        raise ValueError("Specify owner, purpose, basis and protection reason")
    with transaction(root) as db:
        record = _verified(db, root, claim.result)
        db.execute("INSERT OR IGNORE INTO protections VALUES(?,?)", (record.producer, encode(claim)))
    return claim


def end_protection(root, claim, *, stopped, consumer=None):
    """Explicit confirmation of stopped dependence, never a file release or a timeout."""
    if stopped is not True:
        raise ValueError("Confirm end of this exact dependency")
    with transaction(root) as db:
        if not isinstance(claim, Protection) or claim.result.batch != origin(db):
            raise ValueError("Wrong producer")
        changed = db.execute("DELETE FROM protections WHERE producer=? AND requirement=?",
                             (claim.result.producer, encode(claim)))
        if not changed.rowcount:
            return False
        if claim.reason == "binding":
            if consumer is None:
                raise ValueError("Confirm the consuming batch")
            # Retain its original source evidence. A crash can only leave an extra protection.
            with transaction(consumer) as target:
                if origin(target) != claim.owner:
                    raise ValueError("Confirm the consuming batch")
                prefix = receipt(claim.result.batch, claim.result.producer, "")
                active = _users(target)
                if active and any(Path(p) in active for p, in target.execute(
                        "SELECT path FROM frozen_inputs WHERE instr(digest,?)=1", (prefix,))):
                    raise ValueError("Input still in use")
                target.execute("UPDATE frozen_inputs SET retired=1 WHERE instr(digest,?)=1", (prefix,))
        return True


def bind_published(root, source_root, ident, *, kind):
    """Protect at the producer before exposing a cross-batch handoff. Leave protection on interruption."""
    root, source_root = (Path(p).resolve(strict=True) for p in (root, source_root))
    batch = batch_id(source_root)
    ref = Reference(batch, ident)
    if not kind or not batch or not (owner := batch_id(root)):
        raise ValueError("Cross-batch reuse requires identified batches and prerequisite action")
    with transaction(source_root) as db:
        if db.execute("SELECT 1 FROM attempts WHERE id=? AND kind=?", (ident, kind)).fetchone() is None:
            raise ValueError("Actual action differs from prerequisite")
        record = _verified(db, source_root, ref)
        if owner == batch and root != source_root:
            raise ValueError("Conflicting batch locations")
        if root != source_root:
            claim = Protection(ref, owner, "reuse", kind, "binding")
            db.execute("INSERT OR IGNORE INTO protections VALUES(?,?)", (ident, encode(claim)))
    if root != source_root:
        with transaction(source_root) as db:
            if not db.execute("SELECT 1 FROM protections WHERE producer=? AND requirement=?",
                              (ident, encode(claim))).fetchone():
                raise ValueError("Protection ended during handoff")
            _register(root, {f.path: (receipt(batch, ident, f.path.name), list(f.stamp)) for f in record.files},
                      owner=owner)
    return record.files[0].path.parent


def preview_copies(root, attempts, *, cache_bytes=None, added_bytes=0, limit_bytes=None, target_bytes=None):
    """Only report explicitly registered working files. No disposal or recovery inference."""
    entries = []
    for record in inventory(root, attempts, verify=True):
        if record.state != "published":
            entries.append((record.producer, None, "Protected unregistered or unpublished copy"))
            continue
        for file in record.files:
            if file.copy:
                protected = file.product or file.status != "verified" or file.protections or file.users
                reason = ("Protected original, use or " + file.status if protected else
                          "Working copy requires source, usage and reference checks before cleanup")
                entries.append((str(file.path), file.stamp[2] if file.status == "verified" else None, reason))
    excess = 0
    if limit_bytes is not None:
        if cache_bytes is None or target_bytes is None or not (0 <= target_bytes < limit_bytes) or min(cache_bytes, added_bytes) < 0:
            raise ValueError("Specify cache usage, growth and target below limit")
        if cache_bytes + added_bytes > limit_bytes:
            excess = cache_bytes + added_bytes - target_bytes
    return {"copies": entries, "soft_shortfall_bytes": excess}
