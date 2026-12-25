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


def _writer(root):
    file = Path(root).resolve() / _INDEX
    stat = file.stat()
    if file.is_symlink() or not stat.st_ino or stat.st_nlink != 1:
        raise ValueError("Batch index must be an independent local file")
    return encode((str(file), stat.st_dev, stat.st_ino))


def origin(db):
    """Stable scope, independent of drive, display name and the local attempt number."""
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='batch'").fetchone():
        return db.execute("SELECT id FROM batch").fetchone()[0]
    return None  # Historical indexes have no transferable batch identity.


def batch_id(root, *, require_owner=False):
    with read_index(root) as db:
        batch = origin(db)
        if require_owner and (not batch or db.execute("SELECT writer FROM batch").fetchone()[0] != _writer(root)):
            raise ValueError("Require the original managed owner")
        return batch


def operation_status(root, ident):
    """A query alone creates neither a table nor an operation."""
    with read_index(root) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='maintenance'").fetchone():
            row = db.execute("SELECT * FROM maintenance WHERE id=?", (ident,)).fetchone()
            if row:
                return snapshot(dict(row, scope=decode(row["scope"]), authorization=decode(row["authorization"]),
                                     result=decode(row["result"])))


def save_operation(root, entry, *, previous):
    """Compare and advance a single owner's record in a short transaction."""
    with transaction(root) as db:
        if origin(db) != entry["scope"]["owner"]:
            raise ValueError("Different operation owner")
        if previous is None:
            db.execute("""CREATE TABLE IF NOT EXISTS maintenance(
                id TEXT PRIMARY KEY, action TEXT, scope TEXT, authorization TEXT, state TEXT, result TEXT, error TEXT)""")
            db.execute("INSERT INTO maintenance VALUES(?,?,?,?,?,?,?)", (
                entry["id"], entry["action"], encode(entry["scope"]), encode(entry["authorization"]),
                entry["state"], encode(entry["result"]), entry["error"]))
        else:
            changed = db.execute("""UPDATE maintenance SET state=?, result=?, error=?
                WHERE id=? AND scope=? AND state=? AND result=?""", (
                entry["state"], encode(entry["result"]), entry["error"], entry["id"], encode(entry["scope"]),
                previous["state"], encode(previous["result"])))
            if not changed.rowcount:
                raise RuntimeError("Operation changed during review")
            if entry["state"] == "completed" and "archive_job" in entry["result"]:
                db.execute("DELETE FROM archive_progress WHERE job=?", (entry["result"]["archive_job"],))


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
def transaction(root, *, create=False):
    root = Path(root).resolve()
    if not has_index(root) and (not create or any((root / name).exists() for name in ("work", "results"))):
        raise ValueError("Missing batch index, do not recreate execution history")
    mode = "rwc" if create else "rw"
    db = sqlite3.connect((root / _INDEX).as_uri() + "?mode=" + mode, uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            writer = _writer(root)
            if create and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                if any((root / name).exists() for name in ("work", "results")):
                    raise ValueError("Empty index cannot replace execution history")
                db.execute("CREATE TABLE batch(id TEXT PRIMARY KEY, writer TEXT NOT NULL)")
                db.execute("INSERT INTO batch VALUES(?,?)", (uuid4().hex, writer))
                db.execute("""CREATE TABLE protections(
                    producer TEXT, requirement TEXT, PRIMARY KEY(producer,requirement))""")
                db.execute("""CREATE TABLE records(
                    id TEXT PRIMARY KEY, products TEXT, outputs TEXT, sources TEXT, basis TEXT)""")
            elif origin(db) is None:
                raise ValueError("Historical batch is read-only")
            elif db.execute("SELECT writer FROM batch").fetchone()[0] != writer:
                raise ValueError("Batch copy has no write authority")
            yield db
    finally:
        db.close()


def initialize(root, limits=None):
    root.mkdir(exist_ok=True, parents=True)
    with transaction(root, create=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "attempts" in tables and "analyses" not in tables:
            raise ValueError("Historical batch is read-only")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            id TEXT PRIMARY KEY, kind TEXT, key TEXT, status TEXT, charge INTEGER,
            created TEXT DEFAULT CURRENT_TIMESTAMP, pid INTEGER, exit_code INTEGER,
            prepare_s REAL, process_s REAL, command TEXT, upstream TEXT, evidence TEXT,
            method TEXT, products TEXT, copies TEXT, charged_kind TEXT, starts INTEGER, completed INTEGER,
            retry_of TEXT, fresh INTEGER, collect_s REAL, publish_s REAL, usage TEXT,
            outputs TEXT, inputs TEXT)""")
        db.execute("CREATE INDEX IF NOT EXISTS lookup ON attempts(kind,key,status)")
        db.execute("CREATE INDEX IF NOT EXISTS states ON attempts(status)")
        db.execute("""CREATE INDEX IF NOT EXISTS by_scale ON attempts(method,json_extract(usage,'$.disk.scale'))
                      WHERE usage IS NOT NULL""")
        db.execute("""CREATE TABLE IF NOT EXISTS frozen_inputs(
            path TEXT PRIMARY KEY, digest TEXT, stamp TEXT, retired INTEGER NOT NULL DEFAULT 0)""")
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


def attempt(root, ident, *, require_products=False):
    with read_index(root) as db:
        row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
        if require_products and _withdrawn(db, ident):
            raise FileNotFoundError("Trial products withdrawn. Review recovery before use")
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


def space_samples(root, method, scale):
    """Only explicitly comparable, observed trial summaries. No workspace reads."""
    with read_index(root) as db:
        for ident, status, data in db.execute("""
                SELECT id,status,json_extract(usage,'$.disk') FROM attempts
                WHERE method=? AND usage IS NOT NULL AND json_extract(usage,'$.disk.scale')=?""",
                (method, scale)):
            yield ident, status, json.loads(data)


def _pending(db, *, inputs=False):
    columns = "id, inputs, copies" if inputs else "id, status"
    return db.execute(f"SELECT {columns} FROM attempts WHERE status IN ('reserved','running','unknown','finished')")


def outstanding(root):
    with read_index(root) as db:
        return tuple(r[0] for r in _pending(db))


def _withdrawn(db, trial, path=None):
    """Only withdrawn native products affect whole-trial reuse. Copies and replicas do not."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='withdrawn'").fetchone():
        return False
    name = str(path) if path is not None else None
    row = db.execute("""SELECT max(state='unconfirmed') FROM withdrawn
                      WHERE trial=? AND (? IS NULL OR path=?)""", (trial, name, name)).fetchone()
    if row[0]:
        raise ValueError("Unconfirmed disposition. Inspect the affected trial")
    return row[0] is not None


def variants(root, method, kind, key, upstream):
    """Published non-repeat variants in registration order, compact before full."""
    with read_index(root) as db:
        rows = tuple(row[0] for row in db.execute("""
            SELECT id FROM attempts WHERE method=? AND kind=? AND upstream IS ?
              AND (key=? OR substr(key,1,?)=?) AND fresh=0 AND status='published'
            ORDER BY key=?, rowid""", (method, kind, upstream, key, len(key)+1, key+":", key)))
        usable = tuple(i for i in rows if not _withdrawn(db, i))
        return usable, len(usable) != len(rows)


def reserve(root, method, kind, key, upstream, *, fresh, admit, retry_of=None, candidate: Candidate | None = None,
            active=(), lookup=False, inputs=(), usage=None, expected=None):
    """Match, check admission against one consistent ledger and bind a candidate atomically."""
    with (read_index(root) if lookup else transaction(root)) as db:
        new_trial = fresh or retry_of is not None
        match = (method, kind, key, upstream)
        where = "method=? AND kind=? AND key=? AND upstream IS ?"
        if candidate is not None:
            slot = candidate.key()
            bound = db.execute("""SELECT attempt,method,kind,request_key,upstream FROM candidates
                                  WHERE search=? AND parameters=? AND scenario=?""", slot).fetchone()
            if bound:
                if expected is not None and bound["attempt"] != expected:
                    raise ValueError("Candidate evidence changed before binding")
                if _withdrawn(db, bound["attempt"]):
                    raise FileNotFoundError("Bound candidate withdrawn. Restore or read independent results")
                status = db.execute(f"SELECT status FROM attempts WHERE id=? AND {where}",
                                    (bound["attempt"], *match)).fetchone()
                if new_trial or tuple(bound)[1:] != match or not status or status[0] not in ("published", "finished"):
                    raise ValueError("Candidate bound to another request, independent or unfinished trial")
                return bound["attempt"], status[0]
        matches = () if new_trial else db.execute(f"""SELECT id,status,fresh FROM attempts WHERE {where}
            AND fresh IS NOT 1
            AND status IN ('published','finished') ORDER BY rowid""", match)
        hit = next(iter(matches), None)
        if hit and _withdrawn(db, hit["id"]):
            hit = next((r for r in matches if not _withdrawn(db, r["id"])), None)
            if not hit:
                if lookup:
                    return None, "withdrawn"
                raise FileNotFoundError("Published product withdrawn. Review recovery before computing")
        if expected is not None and (not hit or hit["id"] != expected):
            raise ValueError("Candidate evidence changed before binding")
        if hit:
            if hit["fresh"] is None:
                raise ValueError("Historical repeat status unknown, select the original binding explicitly")
            ident, status = hit["id"], hit["status"]
        elif lookup:
            return None, None
        else:
            paths = {Path(p) for p, _ in inputs}
            if paths and any(Path(p) in paths for p, in db.execute("SELECT path FROM frozen_inputs WHERE retired")):
                raise ValueError("Retired prerequisite, bind its source before submitting")
            busy = any(status != "running" or ident not in active for ident, status in _pending(db))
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
            db.execute("""INSERT INTO attempts(id,method,kind,key,upstream,status,charge,retry_of,fresh,inputs,usage)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                       (ident, *match, status, charge, retry_of, repeat, encode(inputs), usage))
        if candidate is not None and not lookup:
            db.execute("INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?)", (*slot, ident, *match, hit is not None))
        return ident, status


def update_attempt(root, ident, previous, status, **facts):
    """Record one state transition without overwriting a concurrent reconciliation."""
    if facts.keys() - {"command", "prepare_s", "pid", "exit_code", "process_s", "charge",
                       "charged_kind", "starts", "completed", "products", "copies", "evidence",
                       "collect_s", "usage", "outputs"}:
        raise ValueError("Unknown trial field")
    with transaction(root) as db:
        fields = "".join(f", {name}=?" for name in facts)
        changed = db.execute(f"UPDATE attempts SET status=?{fields} WHERE id=? AND status=?",
                             (status, *facts.values(), ident, previous))
        if changed.rowcount != 1:
            raise ValueError("Trial status changed")

