"""同一批次只有一个 SQLite 索引。事务不跨越进程调用。"""
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def read_index(root):
    """在同一只读事务内查询已有批次，索引缺失时不创建。"""
    uri = (Path(root) / "index.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        yield db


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

def initialize(root, limits=None):
    root.mkdir(exist_ok=True, parents=True)
    with transaction(root) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            id TEXT PRIMARY KEY, kind TEXT, key TEXT, status TEXT, charge INTEGER,
            created TEXT DEFAULT CURRENT_TIMESTAMP, pid INTEGER, exit_code INTEGER,
            prepare_s REAL, process_s REAL, command TEXT, upstream TEXT, evidence TEXT)""")
        columns = {r[1] for r in db.execute("PRAGMA table_info(attempts)")}
        for column in ("product_sha", "products"):
            if column not in columns:
                db.execute(f"ALTER TABLE attempts ADD COLUMN {column} TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS lookup ON attempts(kind,key,status)")
        db.execute("""CREATE TABLE IF NOT EXISTS points(
            ref TEXT PRIMARY KEY, contract TEXT, stage TEXT, parent TEXT,
            inputs TEXT, result TEXT, UNIQUE(contract,stage))""")
        db.execute("""CREATE TABLE IF NOT EXISTS prism_candidates(
            search TEXT, flight_key TEXT, voltages TEXT, attempt TEXT, analysis TEXT,
            PRIMARY KEY(search,flight_key))""")

        db.execute("""CREATE TABLE IF NOT EXISTS authorization(
            root TEXT PRIMARY KEY, fly INTEGER, solve INTEGER)""")
        if limits is not None:
            if set(limits) != {"fly","solve"} or any(
                    n is not None and (type(n) is not int or n<0) for n in limits.values()):
                raise ValueError("须逐项明确本批额度，非负整数或已授权的不限次 None")
            requested = (str(root.resolve()),limits["fly"],limits["solve"])
            current = db.execute("SELECT * FROM authorization").fetchone()
            if current is None:
                db.execute("INSERT INTO authorization VALUES(?,?,?)",requested)
            elif tuple(current)!=requested:
                raise ValueError("批次根或原授权不匹配")

def reserve(root, kind, key, fresh, upstream, on_reserve=None):
    if kind not in ("fly","solve","prepare","compile","read"):
        raise ValueError(kind)
    with transaction(root) as db:
        if not fresh:
            # A later independent replicate must not silently replace the baseline.
            hit = db.execute("""SELECT id,status FROM attempts WHERE kind=? AND key=? AND upstream IS ?
                              AND status IN ('published','finished') ORDER BY rowid LIMIT 1""",
                             (kind,key,upstream)).fetchone()
            if hit:
                if on_reserve:
                    on_reserve(db, hit[0])
                return hit[0], hit[1]
        if db.execute("SELECT 1 FROM attempts WHERE status IN ('reserved','running','unknown','finished')").fetchone():
            raise RuntimeError("存在在途或待核试次，请先核对原生证据")
        if not fresh and db.execute("SELECT 1 FROM attempts WHERE kind=? AND key=? AND status='failed'",
                                    (kind,key)).fetchone():
            raise RuntimeError("存在失败试次，核查后方可显式重试")
        limit = None
        if kind in ("fly","solve"):
            grant = db.execute("SELECT * FROM authorization WHERE root=?",(str(root.resolve()),)).fetchone()
            if grant is None:
                raise PermissionError("此工作根没有本批原生额度")
            limit = grant[kind]
        if limit is not None and db.execute("SELECT coalesce(sum(charge),0) FROM attempts WHERE kind=?", (kind,)).fetchone()[0] >= limit:
            raise RuntimeError(f"{kind} 额度用尽")
        ident = uuid4().hex[:12]
        db.execute("INSERT INTO attempts(id,kind,key,status,charge,upstream) VALUES(?,?,?,'reserved',?,?)",
                   (ident,kind,key,int(kind in ("fly", "solve")),upstream))
        if on_reserve:
            on_reserve(db, ident)
        return ident, "reserved"

