"""Scoped NTFS handles and per-member evidence. No policy, scheduling or recursive deletion."""
from contextlib import contextmanager, ExitStack
import ctypes as c
from ctypes.wintypes import HANDLE
import os
from pathlib import Path
import stat

from .archives import check_tree
from .assets import _check, _file_info, _open, file_info, protect_inputs
from .index import _writer, batch_id, encode, operation_status, read_index, snapshot, transaction
from .locations import DataRoot, _MARKER
from .results import ArchiveLocation, _probe


if os.name == "nt":
    import msvcrt
    from .assets import _api


def _directory(stack, path, parents):
    for parent in (*reversed(path.parents), path):
        if parent in parents:
            continue
        if parent == Path(parent.anchor):
            fs = c.create_unicode_buffer(32)
            if (not parent.drive.endswith(":") or _api.GetDriveTypeW(str(parent)) != 3
                    or not _api.GetVolumeInformationW(str(parent), None, 0, None, None, None, fs, len(fs))
                    or fs.value != "NTFS"):
                raise ValueError("Disposition requires a fixed local NTFS volume")
        else:
            _open(stack, parent, 128, 3, directory=True)  # Prevent rename of any ancestor.
            if parent.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("Redirected directory")
        parents.add(parent)


class _Rename(c.Structure):
    _fields_ = [("flags", c.c_uint32), ("root", HANDLE), ("length", c.c_uint32), ("name", c.c_wchar)]


def _rename(handle, target):
    name = str(target).encode("utf-16-le")
    buf = c.create_string_buffer(c.sizeof(_Rename) + len(name))
    _Rename.from_buffer(buf).length = len(name)  # Zero flags forbid replacing any existing name.
    c.memmove(c.addressof(buf) + _Rename.name.offset, name, len(name))
    _check(_api.SetFileInformationByHandle(handle, 3, buf, len(buf)))


def _verified_handle(stack, path, stamp, *, change):
    handle = _open(stack, path, 128 | (0x10000 if change else 0), 0 if change else 1)
    # Duplicate only for the CRT's fstat. Compare the same fields as the producer's file stamp.
    duplicate = HANDLE()
    current = HANDLE(-1)
    _check(_api.DuplicateHandle(current, handle, current, c.byref(duplicate), 0, False, 2))
    fd = msvcrt.open_osfhandle(duplicate.value, os.O_RDONLY)
    try:
        info = os.fstat(fd)
    finally:
        os.close(fd)
    if (not info.st_ino or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or _file_info(path, info) != (list(stamp), 1)):
        raise ValueError(f"File identity or link count changed: {path}")
    return handle


@contextmanager
def _safeguard(support, locations=()):
    """Pin the exact evidence on which the omission decision depends, without reading payloads."""
    if os.name != "nt":
        raise OSError("Disposition requires Windows NTFS")
    parents = set()
    with ExitStack() as stack:
        for location in locations:
            _directory(stack, location.path, parents)
            protect_inputs(stack, [location.path / _MARKER])
            if location.status != "verified":
                raise ValueError("Data root changed")
        for path, stamp in support.items():
            _directory(stack, path.parent, parents)
            _verified_handle(stack, path, stamp, change=False)
        yield


def protect_alternatives(reviews, destination, retained):
    """Pin the complete sets reported by retention, including their actual manifest and root."""
    support = {}
    locations = {destination} if destination else set()
    if retained:
        ident, root, path, stamp = retained
        locations.add(DataRoot(ident, Path(root)))
        support[Path(path)] = stamp
    for r in reviews:
        support.update((p, stamp) for _, p, stamp in r.working)
        for _, _, _, inputs in r.technical:
            support.update(inputs)
        online = {(ref, key) for impact in r.impacts for ref in impact.results for key in impact.after.online}
        for record in r.records:
            if (record.selection, "original") in online:
                support.update((f.path, f.stamp) for f in record.files)
        for location, record in r.replicas:
            if (record.selection, location.id) in online:
                support.update((f.path, f.stamp) for f in record.files)
                if isinstance(location, ArchiveLocation):
                    support[location.path.parent/"archive.json"] = location.manifest
                    location = location.root
                locations.add(location)
    return _safeguard(support, locations)


def directory_id(path):
    s = path.stat()
    return s.st_dev, s.st_ino


def _positions(action, original, other):
    if action in ("reinstate", "purge"):
        return other, original if action == "reinstate" else None
    return original, other


@contextmanager
def _member(source, stamp, target, original, parent_id, *, make=False):
    """Hold a single source and its ancestors through the final authorization check."""
    with ExitStack() as stack:
        parents = set()
        _directory(stack, source.parent, parents)
        handle = _verified_handle(stack, source, stamp, change=True)
        if target:
            if make:
                for parent in reversed(target.parents):
                    if parent not in parents:
                        parent.mkdir(exist_ok=True)
                        _directory(stack, parent, parents)
            else:
                _directory(stack, target.parent, parents)
            if target.parent.stat().st_dev != stamp[0] or target.exists():
                raise FileExistsError("Require a vacant destination on the same volume")
        _directory(stack, original.parent, parents)
        if original != source and (original.exists() or original.is_symlink()):
            raise FileExistsError("Original path occupied")
        if directory_id(original.parent) != tuple(parent_id):
            raise ValueError("Original parent changed")
        standard = (c.c_longlong * 3)()
        _check(_api.GetFileInformationByHandleEx(handle, 1, standard, c.sizeof(standard)))
        yield handle, standard[0]


def _change(handle, target):
    if target:
        _rename(handle, target)
    else:
        _check(_api.SetFileInformationByHandle(handle, 4, c.byref(c.c_ubyte(1)), 1))


@contextmanager
def watch(roots, owner):
    """Notice other writers between steps. Take short, ordered transactions only at each change."""
    with ExitStack() as stack:
        databases = {}
        versions = {}
        # Acquire in a fixed order. Commit each producer before acknowledging at the initiator.
        for root in sorted(set(roots)):
            db = databases[root] = stack.enter_context(transaction(root))
            db.execute("""CREATE TABLE IF NOT EXISTS withdrawn(
                path TEXT PRIMARY KEY COLLATE NOCASE, stamp TEXT, trial TEXT, state TEXT, job TEXT, target TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS withdrawn_trial ON withdrawn(trial) WHERE trial IS NOT NULL")
            db.execute("CREATE INDEX IF NOT EXISTS withdrawn_job ON withdrawn(job)")
            versions[root] = db.execute("PRAGMA data_version").fetchone()[0], _writer(root)
            db.commit()

        @contextmanager
        def writing():
            with ExitStack() as commits:
                commits.enter_context(databases[owner])
                for root, db in databases.items():
                    if root != owner:
                        commits.enter_context(db)
                    db.execute("BEGIN IMMEDIATE")
                    if (db.execute("PRAGMA data_version").fetchone()[0], _writer(root)) != versions[root]:
                        raise ValueError("Producer, use or protection changed")
                yield databases
        yield writing


def _confirm(databases, owner, root, job, action, item, target, result, *, inspecting=False):
    """The current location is keyed by producer path. Historical receipts stay at the initiator."""
    db = databases[root]
    _, path, stamp, _, trial = item
    if action in ("reinstate", "purge"):
        where = " WHERE path=? AND stamp=? AND target=? AND state='quarantined'"
        sql = ("DELETE FROM withdrawn" if action == "reinstate" else
               "UPDATE withdrawn SET state='released',target=NULL")
        if not db.execute(sql+where, (path, encode(stamp), str(target))).rowcount:
            if not inspecting or db.execute("SELECT 1 FROM withdrawn WHERE path=?", (path,)).fetchone():
                raise ValueError("No matching quarantine")
    else:
        state = {"quarantine": "quarantined", "release": "released", "unconfirmed": "unconfirmed"}[action]
        row = path, encode(stamp), trial, state, job, str(target) if target else None
        prior = db.execute("SELECT * FROM withdrawn WHERE path=?", (path,)).fetchone() if inspecting else None
        # A damaged target leaves the earlier producer receipt intact. Its current use stays blocked.
        if prior is None:
            db.execute("INSERT INTO withdrawn VALUES(?,?,?,?,?,?)", row)
        elif action != "unconfirmed" and tuple(prior) != row:
            raise ValueError("Conflicting producer receipt")
    _record(databases[owner], job, result)


def _record(db, job, result):
    if not db.execute("UPDATE maintenance SET result=? WHERE id=? AND state IN ('running','unknown')",
                      (encode(result), job)).rowcount:
        raise ValueError("Operation no longer running")


def apply_member(owner, entry, i, other, totals, writing, before):
    """Hold the exact file through authorization. Commit the producer before the owner's receipt."""
    scope, action = entry["scope"], entry["action"]
    item = scope["members"][i]
    batch, name, stamp, parent, _ = item
    producer = Path(scope["producers"].get(batch, owner))
    original = Path(name)
    source, target = _positions(action, original, other)
    with ExitStack() as held:
        handle, allocation = held.enter_context(_member(source, stamp, target, original, parent,
                                                        make=action == "quarantine"))
        if action == "reinstate" and scope["publication"] and i == len(scope["members"])-1:
            # The manifest returns last, after all other original members are back and pinned.
            old = operation_status(owner, scope["previous"])["scope"]["members"]
            restored = {Path(p): s for _, p, s, _, _ in old[1:]}
            held.enter_context(_safeguard(restored))
            check_tree(original.parent, (p.relative_to(original.parent).as_posix() for p in restored))
        before()
        with writing() as databases:
            _change(handle, target)
            held.close()
            if source.exists() or target and file_info(target) != (list(stamp), 1):
                raise RuntimeError("Unconfirmed file operation")
            totals["confirmed"] += 1
            totals["moved" if target else "removed"] += allocation
            _confirm(databases, owner, producer, entry["id"], action, item, other, totals)
    return allocation


def inspect_member(owner, entry, i):
    """Record only the first unacknowledged effect, without repeating any file operation."""
    scope, action, job = entry["scope"], entry["action"], entry["id"]
    item = scope["members"][i]
    batch, name, stamp, parent, _ = item
    original, other = Path(name), None
    if scope["root"]:
        root = DataRoot.open(scope["root"][1])
        if (root.id, str(root.path), *directory_id(root.path)) != scope["root"] or directory_id(original.parent) != parent:
            raise ValueError("Changed root during recovery")
        other = root.location("quarantine", scope["previous"] or job)/original.relative_to(root.path)
    producer = Path(scope["producers"].get(batch, owner))
    if batch_id(producer, require_owner=True) != batch:
        raise ValueError("Producer changed during recovery")
    source, target = _positions(action, original, other)
    observed = _probe(source)
    moved = observed == "missing" and target and _probe(target) == (list(stamp), 1)
    facts = dict(entry["result"])
    with _safeguard({target: stamp} if moved else {}), watch([owner, producer], owner) as writing, writing() as dbs:
        if observed != "missing":
            intact = observed == (list(stamp), 1) and (not target or _probe(target) == "missing")
            facts.update(inspection="unchanged" if intact else "conflict")
        elif moved:
            facts.update(confirmed=i+1, inspection="verified move", allocation_unknown=True)
            _confirm(dbs, owner, producer, job, action, item, other, facts, inspecting=True)
            return snapshot(facts)
        elif action == "purge" and dbs[producer].execute(
                """SELECT 1 FROM withdrawn WHERE job=? AND path=? AND stamp=?
                   AND state='released' AND target IS NULL""", (scope["previous"], name, encode(stamp))).fetchone():
            facts.update(confirmed=i+1, inspection="producer receipt", allocation_unknown=True)
        else:
            facts.update(inspection="unconfirmed")
            if not scope["previous"]:
                _confirm(dbs, owner, producer, job, "unconfirmed", item, None, facts, inspecting=True)
                return snapshot(facts)
        _record(dbs[owner], job, facts)
    return snapshot(facts)


def isolated(root, job):
    with read_index(root) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='withdrawn'").fetchone():
            return {}
        return {Path(name): Path(target) if target else None for name, target in db.execute(
            "SELECT path,target FROM withdrawn WHERE job=?", (job,))}


def check_budget(root, policy, limit, amount):
    """Charge the whole authorized scope on interruption, never count only the freed allocation."""
    with read_index(root) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='maintenance'").fetchone():
            return
        spent, = db.execute("""SELECT coalesce(sum(json_extract(scope,'$.affected_bytes')),0)
            FROM maintenance WHERE json_extract(authorization,'$.policy')=?""", (policy,)).fetchone()
        if spent + amount > limit:
            raise PermissionError("Cumulative release limit exceeded")
