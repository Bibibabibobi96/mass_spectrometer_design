"""One SQLite index per batch. Transactions never span process calls."""
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4


_INDEX = "index.sqlite"


def has_index(root):
    return (Path(root) / _INDEX).is_file()


def encode(value):
    def plain(item):
        if isinstance(item, MappingProxyType):
            return dict(item)
        raise TypeError(type(item))

    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=plain)


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


def decode(value):
    return _freeze(json.loads(value))


def snapshot(value):
    """Own a read-only copy in exactly the representation that will survive a cold read."""
    return decode(encode(value))


@dataclass(frozen=True)
class Candidate:
    search: str
    parameters: object
    case: object = None

    def __post_init__(self):
        if not isinstance(self.search, str) or not self.search.strip():
            raise ValueError("Bind candidate to explicit search")
        object.__setattr__(self, "parameters", snapshot(self.parameters))
        object.__setattr__(self, "case", snapshot(self.case))

    def key(self):
        return self.search, encode(self.parameters), encode(self.case)


@contextmanager
def read_index(root):
    """Query an existing batch in one read-only transaction without creating an index."""
    uri = (Path(root) / _INDEX).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        yield db


@contextmanager
def transaction(root):
    db = sqlite3.connect(root / _INDEX, timeout=10)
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
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "attempts" in tables and ("analyses" not in tables or
                "reused" not in {row[1] for row in db.execute("PRAGMA table_info(candidates)")}):
            raise ValueError("Historical batch lacks per-case candidate binding, preserve index and use new batch")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            id TEXT PRIMARY KEY, kind TEXT, key TEXT, status TEXT, charge INTEGER,
            created TEXT DEFAULT CURRENT_TIMESTAMP, pid INTEGER, exit_code INTEGER,
            prepare_s REAL, process_s REAL, command TEXT, upstream TEXT, evidence TEXT,
            method TEXT, products TEXT, copies TEXT, charged_kind TEXT, starts INTEGER, completed INTEGER,
            retry_of TEXT, fresh INTEGER, collect_s REAL, publish_s REAL, usage TEXT)""")
        if "attempts" in tables:
            columns = {row[1] for row in db.execute("PRAGMA table_info(attempts)")}
            for field in ("retry_of TEXT", "fresh INTEGER", "collect_s REAL", "publish_s REAL", "usage TEXT"):
                if field.split()[0] not in columns:
                    db.execute(f"ALTER TABLE attempts ADD COLUMN {field}")
        db.execute("CREATE INDEX IF NOT EXISTS lookup ON attempts(kind,key,status)")
        db.execute("CREATE TABLE IF NOT EXISTS frozen_inputs(path TEXT PRIMARY KEY,digest TEXT,stamp TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS points(
            ref TEXT PRIMARY KEY, contract TEXT, stage TEXT, parent TEXT,
            inputs TEXT, result TEXT, UNIQUE(contract,stage))""")
        db.execute("""CREATE TABLE IF NOT EXISTS candidates(
            search TEXT, parameters TEXT, scenario TEXT, attempt TEXT, method TEXT, kind TEXT,
            request_key TEXT, upstream TEXT, reused INTEGER NOT NULL, PRIMARY KEY(search,parameters,scenario))""")
        db.execute("""CREATE TABLE IF NOT EXISTS analyses(
            attempt TEXT, evaluation TEXT, result TEXT, PRIMARY KEY(attempt,evaluation))""")
        db.execute("""CREATE TABLE IF NOT EXISTS authorization(
            root TEXT PRIMARY KEY, fly INTEGER, solve INTEGER)""")
        if limits is not None:
            requested = (str(root.resolve()), limits["fly"], limits["solve"])
            current = db.execute("SELECT * FROM authorization").fetchone()
            if current is None:
                db.execute("INSERT INTO authorization VALUES(?,?,?)", requested)
            elif tuple(current) != requested:
                raise ValueError("Batch root or authorization mismatch")


def attempt(root, ident):
    with read_index(root) as db:
        row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
    if row is None:
        raise FileNotFoundError(ident)
    return row


def attempt_costs(root, idents):
    """Read only accounting fields from one batch snapshot, once per trial."""
    with read_index(root) as db:
        columns = {r[1] for r in db.execute("PRAGMA table_info(attempts)")}
        stages = ",".join(k if k in columns else "NULL AS "+k
                          for k in ("prepare_s", "collect_s", "publish_s"))
        for ident in dict.fromkeys(idents):
            row = db.execute(f"""SELECT id,kind,status,charged_kind,starts,charge,process_s,{stages}
                                 FROM attempts WHERE id=?""", (ident,)).fetchone()
            if row is None:
                raise FileNotFoundError(ident)
            yield row


def outstanding(root):
    with read_index(root) as db:
        return tuple(r[0] for r in db.execute(
            "SELECT id FROM attempts WHERE status IN ('reserved','running','unknown','finished')"))


def reserve(root, method, kind, key, upstream, *, fresh, admit, retry_of=None, candidate: Candidate | None = None,
            active=(), reuse_only=False):
    """Match, check admission against one consistent ledger and bind a candidate atomically."""
    with transaction(root) as db:
        new_trial = fresh or retry_of is not None
        match = (method, kind, key, upstream)
        where = "method=? AND kind=? AND key=? AND upstream IS ?"
        if candidate is not None:
            slot = candidate.key()
            bound = db.execute("""SELECT attempt,method,kind,request_key,upstream FROM candidates
                                  WHERE search=? AND parameters=? AND scenario=?""", slot).fetchone()
            if bound:
                status = db.execute(f"SELECT status FROM attempts WHERE id=? AND {where}",
                                    (bound["attempt"], *match)).fetchone()
                if new_trial or tuple(bound)[1:] != match or not status or status[0] not in ("published", "finished"):
                    raise ValueError("Candidate bound to another request, independent or unfinished trial")
                return bound["attempt"], status[0]
        hit = None if new_trial else db.execute(f"""SELECT id,status,fresh FROM attempts WHERE {where}
            AND fresh IS NOT 1
            AND status IN ('published','finished') ORDER BY rowid LIMIT 1""", match).fetchone()
        if hit:
            if hit["fresh"] is None:
                raise ValueError("Historical repeat status unknown, select the original binding explicitly")
            ident, status = hit["id"], hit["status"]
        elif reuse_only:
            return None, None
        else:
            busy = any(status != "running" or ident not in active for ident, status in db.execute(
                "SELECT id,status FROM attempts WHERE status IN ('reserved','running','unknown','finished')"))
            latest = db.execute(f"SELECT id,status,fresh FROM attempts WHERE {where} ORDER BY rowid DESC LIMIT 1",
                                match).fetchone()
            failed = latest["id"] if latest and latest["status"] in ("failed", "not_started") else None
            grant = db.execute("SELECT * FROM authorization WHERE root=?", (str(root.resolve()),)).fetchone()
            spent, = db.execute("SELECT coalesce(sum(charge),0) FROM attempts WHERE coalesce(charged_kind,kind)=?",
                                (kind,)).fetchone()
            charge = admit(kind, busy=bool(busy), failed=failed, retry_of=retry_of,
                           grant=dict(grant) if grant else None, spent=spent)
            ident, status = uuid4().hex[:12], "reserved"
            repeat = latest["fresh"] if retry_of else fresh
            db.execute("""INSERT INTO attempts(id,method,kind,key,upstream,status,charge,retry_of,fresh)
                       VALUES(?,?,?,?,?,?,?,?,?)""", (ident, *match, status, charge, retry_of, repeat))
        if candidate is not None:
            db.execute("INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?)", (*slot, ident, *match, hit is not None))
        return ident, status


def update_attempt(root, ident, previous, status, **facts):
    """Record one state transition without overwriting a concurrent reconciliation."""
    if facts.keys() - {"command", "prepare_s", "pid", "exit_code", "process_s", "charge",
                       "charged_kind", "starts", "completed", "products", "copies", "evidence",
                       "collect_s", "usage"}:
        raise ValueError("Unknown trial field")
    with transaction(root) as db:
        fields = "".join(f", {name}=?" for name in facts)
        changed = db.execute(f"UPDATE attempts SET status=?{fields} WHERE id=? AND status=?",
                             (status, *facts.values(), ident, previous))
        if changed.rowcount != 1:
            raise ValueError("Trial status changed")

