"""同一批次只有一个 SQLite 索引。事务不跨越进程调用。"""
import sqlite3
from contextlib import contextmanager
from uuid import uuid4

@contextmanager
def transaction(root):
    db = sqlite3.connect(root / "index.sqlite", timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()

def initialize(root):
    root.mkdir(exist_ok=True, parents=True)
    with transaction(root) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            id TEXT PRIMARY KEY, kind TEXT, key TEXT, status TEXT, charge INTEGER,
            created TEXT DEFAULT CURRENT_TIMESTAMP, pid INTEGER, exit_code INTEGER,
            prepare_s REAL, process_s REAL, command TEXT, upstream TEXT, evidence TEXT)""")
        db.execute("CREATE INDEX IF NOT EXISTS lookup ON attempts(kind,key,status)")
        db.execute("""CREATE TABLE IF NOT EXISTS points(
            ref TEXT PRIMARY KEY, contract TEXT, stage TEXT, parent TEXT,
            inputs TEXT, result TEXT, UNIQUE(contract,stage))""")

LIMITS = {"fly":20, "solve":3, "prepare":None, "compile":None, "read":None}

def reserve(root, kind, key, fresh, upstream):
    limit = LIMITS[kind]
    with transaction(root) as db:
        if not fresh:
            hit = db.execute("""SELECT id,status FROM attempts WHERE kind=? AND key=?
                              AND status IN ('published','finished') ORDER BY rowid DESC LIMIT 1""",
                             (kind,key)).fetchone()
            if hit:
                return hit[0], hit[1]
        if db.execute("SELECT 1 FROM attempts WHERE status IN ('reserved','running','unknown','finished')").fetchone():
            raise RuntimeError("存在在途或待核试次，请先核对原生证据")
        if limit and db.execute("SELECT coalesce(sum(charge),0) FROM attempts WHERE kind=?", (kind,)).fetchone()[0] >= limit:
            raise RuntimeError(f"{kind} 额度用尽")
        ident = uuid4().hex[:12]
        db.execute("INSERT INTO attempts(id,kind,key,status,charge,upstream) VALUES(?,?,?,'reserved',?,?)",
                   (ident,kind,key,int(bool(limit)),upstream))
        return ident, "reserved"

