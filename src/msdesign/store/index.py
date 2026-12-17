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
            prepare_s REAL, process_s REAL, command TEXT, upstream TEXT, evidence TEXT,
            method TEXT, products TEXT, copies TEXT, charged_kind TEXT, starts INTEGER, completed INTEGER)""")
        columns = {r[1] for r in db.execute("PRAGMA table_info(attempts)")}
        for column in ("method", "products", "copies", "charged_kind", "starts", "completed"):
            if column not in columns:
                dtype = "INTEGER" if column in ("starts", "completed") else "TEXT"
                db.execute(f"ALTER TABLE attempts ADD COLUMN {column} {dtype}")
        db.execute("CREATE INDEX IF NOT EXISTS lookup ON attempts(kind,key,status)")
        db.execute("CREATE TABLE IF NOT EXISTS frozen_inputs(path TEXT PRIMARY KEY,digest TEXT,stamp TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS points(
            ref TEXT PRIMARY KEY, contract TEXT, stage TEXT, parent TEXT,
            inputs TEXT, result TEXT, UNIQUE(contract,stage))""")
        db.execute("""CREATE TABLE IF NOT EXISTS prism_candidates(
            search TEXT, flight_key TEXT, voltages TEXT, attempt TEXT, analysis TEXT,
            PRIMARY KEY(search,flight_key))""")
        db.execute("""CREATE TABLE IF NOT EXISTS authorization(
            root TEXT PRIMARY KEY, fly INTEGER, solve INTEGER)""")
        if limits is not None:
            requested = (str(root.resolve()), limits["fly"], limits["solve"])
            current = db.execute("SELECT * FROM authorization").fetchone()
            if current is None:
                db.execute("INSERT INTO authorization VALUES(?,?,?)", requested)
            elif tuple(current) != requested:
                raise ValueError("批次根或原授权不匹配")


def attempt(root, ident):
    with read_index(root) as db:
        row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
    if row is None:
        raise FileNotFoundError(ident)
    return row


def reserve(root, method, kind, key, upstream, *, fresh, admit, bind=None):
    """Match, check admission against one consistent ledger and bind a candidate atomically."""
    with transaction(root) as db:
        match = (method, kind, key, upstream)
        where = "method=? AND kind=? AND key=? AND upstream IS ?"
        hit = None if fresh else db.execute(f"""SELECT id,status FROM attempts WHERE {where}
            AND status IN ('published','finished') ORDER BY rowid LIMIT 1""", match).fetchone()
        if hit:
            ident, status = hit
        else:
            busy = db.execute("""SELECT 1 FROM attempts WHERE status IN
                ('reserved','running','unknown','finished') LIMIT 1""").fetchone()
            failed = db.execute(f"""SELECT 1 FROM attempts WHERE {where}
                AND status IN ('failed','not_started') LIMIT 1""", match).fetchone()
            grant = db.execute("SELECT * FROM authorization WHERE root=?", (str(root.resolve()),)).fetchone()
            spent, = db.execute("SELECT coalesce(sum(charge),0) FROM attempts WHERE coalesce(charged_kind,kind)=?",
                                (kind,)).fetchone()
            charge = admit(kind, busy=bool(busy), failed=bool(failed) and not fresh,
                           grant=dict(grant) if grant else None, spent=spent)
            ident, status = uuid4().hex[:12], "reserved"
            db.execute("""INSERT INTO attempts(id,method,kind,key,upstream,status,charge)
                       VALUES(?,?,?,?,?,?,?)""", (ident, *match, status, charge))
        if bind:
            bind(db, ident)
        return ident, status


def update_attempt(root, ident, previous, status, **facts):
    """Record one state transition without overwriting a concurrent reconciliation."""
    if facts.keys() - {"command", "prepare_s", "pid", "exit_code", "process_s", "charge",
                       "charged_kind", "starts", "completed", "products", "copies", "evidence"}:
        raise ValueError("未知试次字段")
    with transaction(root) as db:
        fields = "".join(f", {name}=?" for name in facts)
        changed = db.execute(f"UPDATE attempts SET status=?{fields} WHERE id=? AND status=?",
                             (status, *facts.values(), ident, previous))
        if changed.rowcount != 1:
            raise ValueError("试次状态已改变")

