"""Look up recorded outputs without reading their contents or deciding scientific fitness."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from functools import cache
import json
from pathlib import Path
from typing import NamedTuple

from .assets import _register, _saved, check_outputs, file_info, identity, protect_inputs, receipt
from .index import _pending, _writer, batch_id, decode, encode, has_index, origin, read_index, transaction
from .locations import DataRoot, _component, batch_of, directory


class Reference(NamedTuple):
    batch: str
    producer: str
    output: str = "native"
    member: str | None = None


@dataclass(frozen=True, slots=True)
class ArchiveLocation:
    """A published directory, independent of other archives on the same volume."""
    root: DataRoot
    version: tuple[str, str]
    manifest: tuple
    purposes: tuple[str, ...] = field(compare=False)

    @property
    def id(self):
        return f"{self.root.id}/{self.version[0]}"

    @property
    def path(self):
        return self.root.path/"archives"/self.version[0]/"data"

    @property
    def status(self):
        state = self.root.status
        if state != "verified":
            return state
        return _status(_probe(self.path.parent/"archive.json"), self.manifest, replica=True)[0]


class Protection(NamedTuple):
    result: Reference
    owner: str
    purpose: str
    basis: str
    reason: str = "required"
    policy: str = "continuation"
    online: bool = True

    @property
    def pinned(self):
        return self.reason in ("original", "lock", "use", "binding")

    @property
    def group(self):
        return self.owner, self.purpose, self.basis


# Recommended number of independent sets, minimum after ordinary disposition.
RELIABILITY = {"raw": (3, 2), "formal": (2, 2), "baseline": (2, 2), "continuation": (2, 1),
               "cache": (1, 0), "working": (0, 0), "temporary": (0, 0)}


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
    links: int | None
    withdrawal: str | None = None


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
    selection: Reference | None = None
    task: str | None = None

    @property
    def affected(self):
        """Requirements with missing or suspect physical support, distinct from pending verification."""
        return tuple(dict.fromkeys(p for f in self.files if f.status in ("missing", "conflict", "unconfirmed")
                                   for p in f.protections))


def _names(outputs, ref):
    names = dict.fromkeys(n for k, m, files in outputs if k == ref.output
                         and (ref.member is None or ref.member == m) for n in files)
    if not names:
        raise KeyError(ref)
    return tuple(names)


def _probe(path):
    """Observe a path once, even when two registrations disagree about it."""
    try:
        if path.resolve() != path:
            return "conflict"
        return file_info(path)
    except FileNotFoundError:
        return "missing"
    except (OSError, RuntimeError):
        return "unverified"
    except ValueError:
        return "conflict"


def _status(observed, stamp, authoritative=True, *, replica=False):
    if isinstance(observed, str):
        return observed, None
    actual, links = observed
    if replica and links != 1:
        return "conflict", None
    if not authoritative:
        return ("unverified" if actual[2] == stamp[2] else "conflict"), None
    return ("verified", links) if tuple(actual) == stamp else ("conflict", None)


def _users(db):
    active = {}
    for job, inputs, copies in _pending(db, inputs=True):
        staged = json.loads(copies or "{}").values()
        paths = {p for p, value in decode(inputs) if value is not None}
        paths.update(r["source"] for r in staged if "source" in r)
        for path in paths:
            active.setdefault(Path(path), set()).add(job)
    return {path: tuple(sorted(users)) for path, users in active.items()}


def _claims(rows):
    for raw, in rows:
        target, *terms = decode(raw)
        yield Protection(Reference(*target), *terms)


def bindings(root, *, retired=False):
    """Return the consumer's chosen references, even with a disconnected producer."""
    with read_index(root) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='bindings'").fetchone():
            return ()
        return tuple(_claims(db.execute("SELECT requirement FROM bindings WHERE retired=?", (retired,))))


def _holds(db, ident, products, outputs):
    holds = {}
    for claim in _claims(db.execute("SELECT requirement FROM protections WHERE producer=?", (ident,))):
        names = products if claim.result.output == "native" else _names(outputs, claim.result)
        for n in names:
            holds.setdefault(n, []).append(claim)
    return holds


class _Inventory:
    """Share evidence only inside one index snapshot. Independent checks use a fresh view."""

    def __init__(self, db, root, *, readers=None, prior=None):
        self.readers = readers
        self.prior = prior
        self.db, self.root = db, Path(root).resolve()
        self.batch = origin(db)
        self.tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.authority = bool(self.batch and db.execute("SELECT writer FROM batch").fetchone()[0] == _writer(root))
        self.active = _users(db) if self.batch and "attempts" in self.tables else {}
        self._probe = cache(self._observe)
        self._location = cache(lambda location: location.status)
        self._data, self._copies, self.withdrawals = {}, {}, {}

    def _observe(self, path):
        if self.prior and path in self.prior:
            # Reassess the original omission with the independently checked quarantine stamps.
            return list(self.prior[path]), 1
        if self.readers is not None:
            try:
                protect_inputs(self.readers, [path])
            except FileNotFoundError:
                return "missing"
        observed = _probe(path)
        if "withdrawn" in self.tables and self.authority:
            row = self.db.execute("SELECT state,stamp,target,job FROM withdrawn WHERE path=?", (str(path),)).fetchone()
            if row:
                self.withdrawals[path] = row["job"]
                if observed != "missing":
                    return "conflict"
                if row["target"] and _probe(Path(row["target"])) != (json.loads(row["stamp"]), 1):
                    return "unconfirmed"
                return row["state"]
        return observed

    def _production(self, ident):
        if ident in self._data:
            return self._data[ident]
        columns = "kind,status,method,upstream,inputs,products,copies,outputs,starts" if self.batch else "*"
        row = "attempts" in self.tables and self.db.execute(
            f"SELECT {columns} FROM attempts WHERE id=?", (ident,)).fetchone()
        if row:
            data = dict(row)
            state, kind = row["status"], row["kind"]
            path = directory(self.root, ident, published=state == "published", historical=not self.batch)
            method, upstream = data.get("method"), data.get("upstream")
            sources = decode(data.get("inputs") or "[]")
        elif self.batch and (row := self.db.execute("SELECT * FROM records WHERE id=?", (ident,)).fetchone()):
            data, path = dict(row), self.root
            state, kind, method, upstream = "recorded", "record", row["basis"], None
            sources = tuple(Reference(*s) for s in decode(row["sources"]))
        else:
            return None
        products = json.loads(data.get("products") or "{}")
        copies = json.loads(data.get("copies") or "{}")
        outputs = decode(data.get("outputs") or "[]")
        holds = _holds(self.db, ident, products, outputs) if self.batch else {}
        task = None
        if kind == "record" and "technical" in self.tables:
            row = self.db.execute("SELECT task FROM technical WHERE producer=?", (ident,)).fetchone()
            task = row[0] if row else None
        record = Record(self.batch, ident, kind, state, method, upstream, sources, outputs, (), self.authority, task=task)
        self._data[ident] = record, path, products, copies, holds, bool(self.batch and state == "failed" and _saved(data))
        return self._data[ident]

    def read(self, item, verify=False):
        ref = item if isinstance(item, Reference) else None
        ident = ref.producer if ref else item
        if ref and (not self.batch or ref.batch != self.batch):
            raise ValueError("Foreign or unidentified result")
        if not isinstance(ident, str) or not ident:
            raise ValueError("Specify one producer or result")
        info = self._production(ident)
        if info is None:
            if ref:
                raise KeyError(ident)
            return Record(self.batch, ident, "unknown", "unrecorded", None, None, (), (), (), self.authority)
        record, path, products, copies, holds, saved = info
        state = record.state
        if state == "finished" and verify and not path.exists():
            path = directory(self.root, ident, published=True, historical=not self.batch)
        if ref:
            if ref.output == "native" and ref.member is None and state == "published":
                selected = products
            elif state in ("published", "recorded") or (ref.output == "saved" and saved):
                selected = _names(record.outputs, ref)
            else:
                raise ValueError("Result was not published or independently saved")
        else:
            selected = dict.fromkeys((*products, *copies))
        files = []
        for n in selected:
            entry = copies.get(n, {})
            if not isinstance(entry, dict):
                entry = {"stamp": entry}
            stamp = tuple(products.get(n) or entry["stamp"])
            local = Path(n)
            if path != self.root:
                _component(n)
            elif local.anchor or ".." in local.parts:
                raise ValueError("File outside record")
            file = path / local
            status, links = (_status(self._probe(file), stamp, self.authority or not self.batch)
                             if verify else ("unverified", None))
            if entry.get("stamp") and tuple(entry["stamp"]) != stamp:
                status = "conflict"
            files.append(File(file, stamp, status, n in products, n in copies, entry.get("source"),
                              entry.get("receipt"), entry.get("adjusted_from"), tuple(holds.get(n, ())),
                              self.active.get(file, ()), links, self.withdrawals.get(file)))
        return replace(record, files=tuple(files), selection=ref)

    def replicas(self, record):
        if not record.authoritative:
            return {}
        key = record.selection or record.producer
        if key not in self._copies:
            copies = self._copies[key] = {}
            if "replicas" in self.tables:
                rows = self.db.execute("SELECT location,folder,files FROM replicas WHERE producer=?", (record.producer,))
                copies.update({DataRoot(k, Path(folder)): decode(raw) for k, folder, raw in rows})
            if "archived" in self.tables:
                rows = self.db.execute("""SELECT root,folder,archive,digest,manifest,purposes,files
                                          FROM archived WHERE result=?""", (encode(key),))
                for root, folder, ident, digest, manifest, purposes, files in rows:
                    place = ArchiveLocation(DataRoot(root, Path(folder)), (ident, digest),
                                            decode(manifest), decode(purposes))
                    copies[place] = decode(files)
        return self._copies[key]

    def at(self, record, location, stamps, *, projected=False):
        base = location.path / record.batch
        status = "verified" if projected else self._location(location)
        files = []
        for f in record.files:
            name = f.path.relative_to(self.root).as_posix()
            path = base / name
            stamp = stamps.get(name)
            state, links = (status if stamp else "unrecorded"), None
            if stamp and (state == "verified" or state == "missing" and "withdrawn" in self.tables):
                state, links = _status(self._probe(path), stamp, replica=True)
                if state == "verified" and status != "verified":
                    state = status
            files.append(replace(f, path=path, stamp=stamp or f.stamp, status=state, links=links,
                                 withdrawal=self.withdrawals.get(path),
                                 users=self.active.get(path, ()), copy=True, product=False, source=str(f.path)))
        return replace(record, files=tuple(files), authoritative=False)

    def related(self, records, removed):
        """Match protection groups and directly affected outputs, even without explicit claims."""
        paths = {f.path for r in records.values() for f in r.files}
        if not paths or not self.authority:
            return (), ()
        touched = paths.intersection(removed)
        if removed:
            for record in records.values():
                for location, stamps in self.replicas(record).items():
                    base = location.path / self.batch
                    touched.update(self.root / name for name in stamps if base / name in removed)
        names = [p.relative_to(self.root).as_posix() for p in paths]
        owners = {p.parent.name for p in paths if p.parent.parent in (self.root/"results", self.root/"work")}
        owners.update(k for k, in self.db.execute("""SELECT DISTINCT records.id FROM records, json_each(records.products) AS file
            WHERE (? OR records.id IN (SELECT producer FROM protections))
            AND file.key COLLATE NOCASE IN (SELECT value FROM json_each(?))""", (bool(touched), encode(names))))
        keys = {p.group for r in records.values() for f in r.files for p in f.protections}
        related = []
        for owner in sorted(owners):
            if info := self._production(owner):
                record, folder, _, _, holds, _ = info
                keys.update(p.group for name, claims in holds.items() if folder/name in paths for p in claims)
                if touched and record.state in ("published", "recorded"):
                    related.extend(Reference(self.batch, owner, k, m) for k, m, files in record.outputs
                                   if any(folder/n in touched for n in files))
        groups = defaultdict(list)
        if keys:
            for claim in _claims(self.db.execute("SELECT requirement FROM protections")):
                if claim.group in keys and not (claim.result.output == "archive" and claim.reason == "lock"
                                                and not self._production(claim.result.producer)):
                    groups[claim.group].append(claim)
        return tuple(tuple(g) for g in groups.values()), related

    def verified(self, result, *, replica=None):
        if not isinstance(result, Reference):
            raise TypeError("Specify a stable result reference")
        record = self.read(result, replica is None)
        if replica is not None:
            record = self.at(record, replica, self.replicas(record)[replica])
        if not record.files or any(file.status != "verified" for file in record.files):
            raise ValueError("Missing or unverified result evidence")
        return record


def inventory(root, items, *, verify=False):
    """Read explicit trial IDs or scoped references. Verification checks only selected file stamps."""
    if isinstance(items, (str, Reference)):
        raise TypeError("List individual producers or references")
    with read_index(root) as db:
        view = _Inventory(db, root)
        return tuple(view.read(item, verify) for item in dict.fromkeys(items))


class Size(NamedTuple):
    referenced_bytes: int
    verified_bytes: int
    unresolved: tuple[Path, ...]
    by_volume: tuple[tuple[int, int], ...]
    unaccounted: tuple[tuple[str | None, str], ...]
    quarantined_bytes: int


def usage(records):
    """Sum selected logical references and the verified physical union by file identity."""
    seen, volumes, unresolved, unaccounted = set(), {}, {}, []
    referenced = quarantined = 0
    for record in records:
        if not record.files:
            unaccounted.append((record.batch, record.producer))
        for file in record.files:
            if file.status == "unrecorded":
                continue
            device, inode, size = file.stamp[:3]
            referenced += size
            if file.status == "released":
                continue
            if file.status not in ("verified", "quarantined") or not inode:
                unresolved[file.path] = None
            elif (device, inode) not in seen:
                if file.status == "quarantined":
                    quarantined += size
                else:
                    volumes[device] = volumes.get(device, 0) + size
                seen.add((device, inode))
    return Size(referenced, sum(volumes.values()), tuple(unresolved), tuple(sorted(volumes.items())),
                tuple(unaccounted), quarantined)


def register_replica(root, result, location):
    """Attest an existing byte copy in <marked root>/<batch>. Never copy or adopt an index."""
    root = Path(root).resolve()
    if not isinstance(location, DataRoot):
        raise TypeError("Specify a marked data root")
    with read_index(root) as db:
        view = _Inventory(db, root)
        original = view.verified(result)
        if not original.authoritative or location.status != "verified":
            raise ValueError("Require the original producer and a verified location")
        previous = view.replicas(original).get(location, {})
    stamps = {}
    for file in original.files:
        name = file.path.relative_to(root).as_posix()
        path = location.path / result.batch / name
        if path.resolve() != path or path.is_relative_to(root):
            raise ValueError("Require an independent replica path")
        values, links = file_info(path)
        if links != 1:
            raise ValueError("Require an independent replica path")
        stamp = tuple(values)
        if name in previous:
            if previous[name] != stamp:
                raise ValueError("Registered replica changed")
            continue
        if not stamp[1] or stamp[:2] == file.stamp[:2] or stamp[2] != file.stamp[2]:
            raise ValueError("Linked or different replica")
        with file.path.open("rb") as source, path.open("rb") as target:
            for block in iter(lambda: source.read(1024*1024), b""):
                if target.read(len(block)) != block:
                    raise ValueError("Different replica content")
        stamps[name] = stamp
    with transaction(root) as db:
        view = _Inventory(db, root)
        current = view.verified(result)
        db.execute("""CREATE TABLE IF NOT EXISTS replicas(
            producer TEXT, location TEXT, folder TEXT, files TEXT, PRIMARY KEY(producer,location))""")
        if db.execute("SELECT 1 FROM replicas WHERE location=? AND folder<>?",
                      (location.id, str(location.path))).fetchone():
            raise ValueError("Conflicting replica location")
        registered = view.replicas(current).get(location, {})
        merged = {**registered, **stamps}
        if (registered != previous or current.files != original.files or
                any(f.status != "verified" for f in view.at(current, location, merged).files)):
            raise ValueError("Evidence changed during verification")
        if stamps:
            db.execute("INSERT OR REPLACE INTO replicas VALUES(?,?,?,?)",
                       (result.producer, location.id, str(location.path), encode(merged)))


@contextmanager
def open_results(root, results, *, replica=None, required=()):
    """Use one snapshot for all selected results. Check each distinct file again on exit."""
    with ExitStack() as readers:
        with read_index(root) as db:
            view = _Inventory(db, root, readers=readers)
            records = tuple(view.verified(ref, replica=replica) for ref in dict.fromkeys(results))
        if not records:
            raise ValueError("Select at least one result")
        required = set(required)
        for record in records:
            if missing := required.difference(f.path.name for f in record.files):
                raise ValueError(f"Insufficient recorded coverage: {sorted(missing)}")
        files = {f.path: f.stamp for record in records for f in record.files}
        yield records
        if ((replica and replica.status != "verified")
                or any(_status(_probe(p), stamp, replica=replica is not None)[0] != "verified"
                       for p, stamp in files.items())):
            raise ValueError("Evidence changed during read")


@contextmanager
def access(root, result, **selection):
    with open_results(root, [result], **selection) as (record,):
        yield tuple(file.path for file in record.files)


def verify_extraction(work, version, folder, output):
    """A valid pair of tables is not necessarily the pair published by this trial."""
    root = batch_of(work)
    if not has_index(root):
        return
    with read_index(root) as db:
        view = _Inventory(db, root)
        if view.batch:
            record = view.verified(Reference(view.batch, version, output))
            if (len(record.sources) != 1 or record.sources[0][:2] != (view.batch, work.name)
                    or any(f.path.parent != folder.absolute() for f in record.files)):
                raise ValueError("Extraction differs from its registered source")


def extraction_source(work, output):
    """Distinguish a managed publication from independent, unindexed input."""
    work = Path(work).resolve()
    root = batch_of(work)
    if not has_index(root):
        return root, None
    with read_index(root) as db:
        view = _Inventory(db, root)
        if not view.authority or work != directory(root, work.name, published=True):
            raise ValueError("Use a published production at its writable origin")
        record = view.read(work.name)
        if record.state != "published":
            raise ValueError("Missing source publication")
        if not any(k == output for k, *_ in record.outputs):
            output = "native"
        source = Reference(view.batch, work.name, output)
        view.verified(source)
    return root, source


def record_result(root, producer, outputs, *, basis, sources, expected=None):
    """Bind an existing independent production, e.g. a paired observation, exactly once."""
    return _record(root, producer, outputs, basis, sources, expected)


@contextmanager
def technical_output(root, producer, names, *, task, role, method, sources=()):
    """Create a private, one-use output or derived cache. Only a normal exit seals its scope."""
    root = Path(root).resolve(strict=True)
    folder = root/"technical"/_component(producer)
    sources = tuple(sources)
    names = tuple(_component(n) for n in names)
    if (not names or len(set(map(str.casefold, names))) != len(names) or folder.resolve() != folder
            or not isinstance(task, str) or not task.strip() or role not in ("temporary", "cache", "costly")
            or (role == "temporary") != (not sources)
            or not isinstance(method, str) or not method.strip()):
        raise ValueError("Specify a new task-owned output and its direct inputs")
    folder.mkdir(parents=True, exist_ok=False)
    yield folder
    _record(root, producer, [(role, None, [folder/n for n in names])], method, sources, None, task)


def _record(root, producer, outputs, basis, sources, expected, task=None):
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
        if task and len(local) != len(sources):
            raise ValueError("Use locally registered inputs for reconstructible caches")
        if local:
            # Only earlier, registered results may be direct local sources.
            view = _Inventory(db, root)
            for ref in local:
                if task:
                    view.verified(ref)
                else:
                    view.read(ref)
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
        if expected is not None and {n: tuple(stamp) for n, stamp in products.items()} != expected:
            raise ValueError("Input changed during admission")
        db.execute("INSERT INTO records VALUES(?,?,?,?,?)",
                   (producer, encode(products), encode(outputs), encode(sources), basis))
        if task:
            db.execute("CREATE TABLE IF NOT EXISTS technical(producer TEXT PRIMARY KEY, task TEXT)")
            db.execute("INSERT INTO technical VALUES(?,?)", (producer, task))
    return tuple(Reference(batch, producer, k, m) for k, m, _ in outputs)


def derived(root, source):
    """Direct independent productions in this batch only, queried on demand."""
    with read_index(root) as db:
        if not origin(db):
            raise ValueError("Historical results have no registered source links")
        return tuple(k for k, sources in db.execute("SELECT id,sources FROM records") if source in decode(sources))


def protect(root, claim):
    """One producer-side requirement per exact owner, purpose, reason, scope and basis."""
    if (not isinstance(claim, Protection) or not isinstance(claim.result, Reference) or type(claim.online) is not bool
            or not all(isinstance(v, str) and v.strip() for v in claim[1:-1])
            or claim.policy not in RELIABILITY or (claim.policy == "continuation" and not claim.online)
            or claim.reason not in ("required", "original", "reuse", "temporary", "lock", "use")):
        raise ValueError("Specify owner, purpose, basis and protection reason")
    with transaction(root) as db:
        view = _Inventory(db, root)
        if (claim.reason == "lock" and claim.result.output == "archive" and not claim.result.member
                and claim.result.batch == view.batch and "maintenance" in view.tables
                and db.execute("""SELECT 1 FROM maintenance WHERE id=? AND state='completed'
                                  AND json_extract(result,'$.published') IS NOT NULL
                                  AND json_extract(result,'$.restored') IS NULL""", (claim.result.producer,)).fetchone()):
            db.execute("INSERT OR IGNORE INTO protections VALUES(?,?)", (claim.result.producer, encode(claim)))
            return claim
        if claim.reason == "lock":
            record = view.read(claim.result, verify=True)
            if not all(f.status in ("verified", "quarantined") for f in record.files):
                raise ValueError("Lock requires verified or quarantined evidence")
        else:
            record = view.verified(claim.result)
        db.execute("INSERT OR IGNORE INTO protections VALUES(?,?)", (record.producer, encode(claim)))
    return claim


def _reference(root, record, path):
    if record.kind == "record":
        return f"record:{record.batch}/{record.producer}/{path.relative_to(root).as_posix()}"
    return receipt(record.batch, record.producer, path.name)


def end_protection(root, claim, *, stopped, consumer=None):
    """Explicit confirmation of stopped dependence, never a file release or a timeout."""
    if stopped is not True:
        raise ValueError("Confirm end of this exact dependency")
    with transaction(root) as db:
        if not isinstance(claim, Protection) or claim.result.batch != origin(db):
            raise ValueError("Wrong producer")
        ident = claim.result.producer
        changed = db.execute("DELETE FROM protections WHERE producer=? AND requirement=?", (ident, encode(claim)))
        if not changed.rowcount:
            return False
        if claim.reason == "binding":
            if consumer is None:
                raise ValueError("Confirm the consuming batch")
            # Retain its original source evidence. A crash can only leave an extra protection.
            with transaction(consumer) as target:
                if origin(target) != claim.owner:
                    raise ValueError("Confirm the consuming batch")
                selected = _Inventory(db, root).read(claim.result)
                active = _users(target)
                remaining = set()
                if target.execute("SELECT 1 FROM sqlite_master WHERE name='bindings'").fetchone():
                    target.execute("UPDATE bindings SET retired=1 WHERE requirement=?", (encode(claim),))
                    remaining.update(_claims(target.execute("SELECT requirement FROM bindings WHERE retired=0")))
                for file in selected.files:
                    # A producer hold left by an interrupted handoff never granted access.
                    if remaining.intersection(file.protections):
                        continue
                    if file.path in active:
                        raise ValueError("Input still in use")
                    target.execute("UPDATE frozen_inputs SET retired=1 WHERE path=? AND digest=?",
                                   (str(file.path), _reference(Path(root).resolve(), selected, file.path)))
        return True


def bind_published(root, source_root, ident, *, kind, purpose="reuse"):
    """Protect at the producer before exposing a cross-batch handoff. Leave protection on interruption."""
    root, source_root = (Path(p).resolve(strict=True) for p in (root, source_root))
    batch = batch_id(source_root)
    ref = ident if isinstance(ident, Reference) else Reference(batch, ident)
    ident = ref.producer
    if not kind or not batch or not (owner := batch_id(root)) or not isinstance(purpose, str) or not purpose.strip():
        raise ValueError("Cross-batch reuse requires identified batches and prerequisite action")
    with transaction(source_root) as db:
        record = _Inventory(db, source_root).verified(ref)
        if record.kind != kind or record.state != ("recorded" if kind == "record" else "published"):
            raise ValueError("Actual action differs from prerequisite")
        if owner == batch and root != source_root:
            raise ValueError("Conflicting batch locations")
        if root != source_root:
            claim = Protection(ref, owner, purpose, kind, "binding")
            db.execute("INSERT OR IGNORE INTO protections VALUES(?,?)", (ident, encode(claim)))
    if root != source_root:
        with transaction(source_root) as db:
            if not db.execute("SELECT 1 FROM protections WHERE producer=? AND requirement=?",
                              (ident, encode(claim))).fetchone():
                raise ValueError("Protection ended during handoff")
            _register(root, {f.path: (_reference(source_root, record, f.path), list(f.stamp)) for f in record.files},
                      binding=claim)
    return source_root if kind == "record" else record.files[0].path.parent
