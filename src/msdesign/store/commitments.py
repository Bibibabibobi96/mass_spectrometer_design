"""Only active workstation writes. No trial history, resource decisions or process control."""
from contextlib import closing, contextmanager
from copy import deepcopy
import json
import sqlite3


@contextmanager
def commitments(folder, *, write=False):
    """One short snapshot or atomic change set across local volumes."""
    path = folder/"space.sqlite"
    marker = folder/"space.id"
    if not path.exists() and not marker.exists():
        if not write:
            yield {}
            return
        folder.mkdir(parents=True, exist_ok=True)
        try:
            path.touch(exist_ok=False)
        except FileExistsError:
            pass
        else:
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE active(id TEXT PRIMARY KEY, entry TEXT NOT NULL)")
            with marker.open("x", encoding="ascii") as f:
                f.write(str(path.stat().st_ino))
    if (not marker.is_file() or not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1
            or marker.read_text(encoding="ascii") != str(path.stat().st_ino)):
        raise RuntimeError("Recover workstation space records before admitting writes")
    with closing(sqlite3.connect(path.as_uri()+"?mode="+("rw" if write else "ro"), uri=True, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        active = {k: json.loads(data) for k, data in db.execute("SELECT * FROM active")}
        before = deepcopy(active) if write else None
        yield active
        if write:
            db.executemany("DELETE FROM active WHERE id=?", ((k,) for k in before.keys()-active.keys()))
            db.executemany("INSERT OR REPLACE INTO active VALUES(?,?)",
                           ((k, json.dumps(v, allow_nan=False)) for k, v in active.items() if before.get(k) != v))
