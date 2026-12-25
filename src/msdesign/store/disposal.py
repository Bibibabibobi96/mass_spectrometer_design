"""Scoped NTFS handles and per-member evidence. No policy, scheduling or recursive deletion."""
from contextlib import contextmanager, ExitStack
import ctypes as c
from ctypes.wintypes import HANDLE
import os
from pathlib import Path
import stat

from .assets import _file_info
from .index import _writer, encode, read_index, transaction
from .locations import _MARKER


if os.name == "nt":
    import msvcrt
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
def safeguard(support, locations=()):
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


@contextmanager
def member(source, stamp, target, original, parent_id, *, make=False):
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
        parent = original.parent.stat()
        if (parent.st_dev, parent.st_ino) != tuple(parent_id):
            raise ValueError("Original parent changed")
        standard = (c.c_longlong * 3)()
        _check(_api.GetFileInformationByHandleEx(handle, 1, standard, c.sizeof(standard)))
        yield handle, standard[0]


def change(handle, target):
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


def confirm(databases, owner, root, job, action, item, target, result, *, inspecting=False):
    """The current location is keyed by producer path. Historical receipts stay at the initiator."""
    db = databases[root]
    _, path, stamp, _, trial = item
    db.execute("""CREATE TABLE IF NOT EXISTS withdrawn(
        path TEXT PRIMARY KEY COLLATE NOCASE, stamp TEXT, trial TEXT, state TEXT, job TEXT, target TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS withdrawn_trial ON withdrawn(trial) WHERE trial IS NOT NULL")
    db.execute("CREATE INDEX IF NOT EXISTS withdrawn_job ON withdrawn(job)")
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
        if not prior or tuple(prior) != row:
            db.execute("INSERT INTO withdrawn VALUES(?,?,?,?,?,?)", row)
    if not databases[owner].execute("UPDATE maintenance SET result=? WHERE id=? AND state IN ('running','unknown')",
                                   (encode(result), job)).rowcount:
        raise ValueError("Operation no longer running")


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
