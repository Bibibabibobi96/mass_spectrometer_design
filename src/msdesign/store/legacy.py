"""Read historical evidence from a consistent snapshot of the old repository's catalog."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def _snapshot(path):
    uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    return closing(sqlite3.connect(uri, uri=True))


def find_references(snapshot, reference):
    """Find a historical name even if the corresponding files no longer exist."""
    with _snapshot(snapshot) as db:
        return {
            table: db.execute(f"SELECT id, path FROM {table} WHERE id LIKE ? OR path LIKE ?",
                              (f"%{reference}%",) * 2).fetchall()
            for table in ("runs", "assets", "run_execution")
        }


@contextmanager
def open_archive(root, snapshot):
    root, snapshot = Path(root).resolve(strict=True), Path(snapshot).resolve(strict=True)
    if snapshot.is_relative_to(root):
        raise ValueError("Supply the confirmed consistent snapshot outside the old Store")
    with _snapshot(snapshot) as db:
        yield _Archive(root, db)


@dataclass(frozen=True)
class _Archive:
    _root: Path
    _db: sqlite3.Connection

    def read(self, record):
        path = Path(record["path"]).resolve()
        if not path.is_relative_to(self._root):
            raise ValueError(f"Outside the supplied old Store: {path}")
        data = path.read_bytes()
        if len(data) != record["bytes"] or sha256(data).hexdigest().upper() != record["sha256"].upper():
            raise ValueError(f"Archived evidence changed: {path}")
        return data

    def receipt(self, ident, filename, *, asset=False):
        table = "assets" if asset else "runs"
        row = self._db.execute(f"SELECT path, records FROM {table} WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise KeyError(ident)
        path, records = row
        record = json.loads(records)[filename]
        return json.loads(self.read({**record, "path": self._root / path / filename}))

    def native_manifest(self, run_id):
        row = self._db.execute("SELECT asset_id FROM native_run_ids WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return self.receipt(row[0], f"runs/{run_id}/run_manifest.json", asset=True)
