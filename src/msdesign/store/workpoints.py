"""Persist sealed point records and bind a candidate to its actual reservation."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping
from uuid import uuid4

from .index import Candidate, decode, encode, read_index, snapshot, transaction


def _require_study(db, study, contract):
    row = db.execute("SELECT inputs FROM local_studies WHERE study=?", (study,)).fetchone()
    if not row or row[0] != encode(contract):
        raise ValueError("Local study inputs differ or are missing")


def local_results(root, study, contract):
    """Read existing outcomes only. An outstanding claim has no proof of completion."""
    with read_index(root) as db:
        _require_study(db, study, contract)
        return tuple((key, decode(item), status, decode(value)) for key, item, status, value in db.execute(
            "SELECT position,item,status,value FROM local_calls WHERE study=? ORDER BY position", (study,)))


class LocalResults:
    """One immutable contract and compact JSON values or references per independent call."""

    def __init__(self, root, study, contract, *, continue_existing=False):
        if not isinstance(study, str) or not study.strip() or not isinstance(contract, Mapping) or not contract:
            raise ValueError("Specify a study and a versioned scientific contract")
        self.root, self.study, self._claims = Path(root).resolve(), study, {}
        if continue_existing:
            with read_index(root) as db:
                _require_study(db, study, contract)
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with transaction(self.root, create=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS local_studies(study TEXT PRIMARY KEY, inputs TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS local_calls(
                study TEXT, position INTEGER, item TEXT, token TEXT, status TEXT, value TEXT, needs_check INTEGER,
                PRIMARY KEY(study,position))""")
            db.execute("INSERT INTO local_studies VALUES(?,?)", (study, encode(contract)))

    def claim(self, key, item, *, needs_check=False, reuse_only=False):
        if type(key) is not int or key < 0:
            raise ValueError("Expected a stable nonnegative study position")
        inputs = encode(item)
        with (read_index(self.root) if reuse_only else transaction(self.root)) as db:
            if not reuse_only:
                token = uuid4().hex
                inserted = db.execute("""INSERT INTO local_calls VALUES(?,?,?,?,'unconfirmed','null',?)
                    ON CONFLICT(study,position) DO NOTHING""", (self.study, key, inputs, token, needs_check))
            if reuse_only or not inserted.rowcount:
                row = db.execute("SELECT item,status,value,needs_check FROM local_calls WHERE study=? AND position=?",
                                 (self.study, key)).fetchone()
                if row is None:
                    return None
                if inputs != row[0] or needs_check != row[3]:
                    raise ValueError(f"Changed local work at position {key}")
                if row[1] not in ("produced", "completed"):
                    raise RuntimeError(f"Local work {key} is {row[1]}, inspect before continuing")
                return row[1], decode(row[2])
        self._claims[key] = token, needs_check
        return None

    def _finish(self, key, status, value):
        token, needs_check = self._claims.get(key, (None, False))
        if needs_check and status == "completed":
            status = "produced"
        with transaction(self.root) as db:
            row = db.execute("""UPDATE local_calls SET status=?,value=? WHERE study=? AND position=?
                AND token=? AND status='unconfirmed'""",
                (status, encode(value), self.study, key, token))
            if row.rowcount != 1:
                raise ValueError("Stale or foreign local completion")
        del self._claims[key]

    def complete(self, key, value):
        value = snapshot(value)
        self._finish(key, "completed", value)
        return value

    def confirm(self, key, value):
        """Accept only this exact previously recorded reference, after the owner's check."""
        with transaction(self.root) as db:
            row = db.execute("""UPDATE local_calls SET status='completed'
                WHERE study=? AND position=? AND status='produced' AND value=?""",
                (self.study, key, encode(value)))
            if row.rowcount != 1:
                raise ValueError("Not the pending local product")

    def fail(self, key, error, *, unknown):
        self._finish(key, "unknown" if unknown else "failed", f"{type(error).__name__}: {error}")


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True)
class Point:
    ref: str
    stage: str
    parent: str | None
    inputs: Mapping
    result: Mapping


def _decode(row):
    inputs, result = (decode(row[k]) for k in ("inputs", "result"))
    point = Point(row["ref"], row["stage"], row["parent"], inputs, result)
    shared = row["contract"] == digest(inputs)
    if ((not shared and row["contract"] != digest([point.parent, inputs]))
            or point.ref != digest([row["contract"], point.stage, point.parent, result])):
        raise ValueError("Operating point chain differs from sealed input")
    return point, shared


def point_chain(root, ref):
    """Read one consistent chain, newest first. The caller owns stage semantics."""
    chain = []
    with read_index(root) as db:
        while ref:
            row = db.execute("SELECT * FROM points WHERE ref=?", (ref,)).fetchone()
            if row is None:
                raise KeyError(ref)
            point, shared = _decode(row)
            if shared and chain and previous_shared and point.inputs != chain[-1].inputs:
                raise ValueError("Operating point chain differs from sealed input")
            chain.append(point)
            previous_shared = shared
            ref = point.parent
    return chain


def find_point(root, contract, stage):
    with read_index(root) as db:
        row = db.execute("SELECT * FROM points WHERE contract=? AND stage=?", (contract, stage)).fetchone()
    return _decode(row)[0] if row else None


def record_point(root, contract, stage, parent, inputs, result):
    result = snapshot(result)
    ref = digest([contract, stage, parent, result])
    with transaction(root) as db:
        db.execute("INSERT INTO points VALUES(?,?,?,?,?,?)",
                   (ref, contract, stage, parent, encode(inputs), encode(result)))
    return Point(ref, stage, parent, inputs, result)


@dataclass(frozen=True)
class Measurement:
    candidate: Candidate
    attempt: str | None
    status: str | None
    analysis: object
    kind: str
    upstream: str | None
    method: str
    request_key: str
    charge: int | None
    starts: int | None
    process_s: float | None
    reused: bool


_MATCH = """a.id=c.attempt AND a.method=c.method AND a.kind=c.kind
            AND a.key=c.request_key AND a.upstream IS c.upstream"""


def candidate_attempts(root, search, *, evaluation):
    """Recover in proposal order. A broken binding remains visible with no result."""
    with read_index(root) as db:
        rows = db.execute(f"""
            SELECT c.parameters,c.scenario,a.id,a.status,r.result,c.kind,c.upstream,
                   c.method,c.request_key,a.charge,a.starts,a.process_s,c.reused
            FROM candidates c LEFT JOIN attempts a ON {_MATCH}
            LEFT JOIN analyses r ON r.attempt=a.id AND r.evaluation=? AND a.status='published'
            WHERE c.search=? ORDER BY c.rowid""", (encode(evaluation), search)).fetchall()
    analyses, result = {}, []
    for params, case, ident, status, data, *facts, reused in rows:
        if data and ident not in analyses:
            analyses[ident] = decode(data)
        candidate = Candidate(search, json.loads(params), json.loads(case))
        result.append(Measurement(candidate, ident, status, analyses.get(ident), *facts, bool(reused)))
    return tuple(result)


def record_analysis(root, candidate, ident, analysis, *, evaluation):
    """One immutable interpretation per published attempt and full evaluation identity."""
    if analysis is None:
        raise ValueError("Missing analysis result")
    with transaction(root) as db:
        written = db.execute(f"""INSERT OR IGNORE INTO analyses
            SELECT a.id,?,? FROM candidates c JOIN attempts a ON {_MATCH}
            WHERE c.search=? AND c.parameters=? AND c.scenario=? AND a.id=? AND a.status='published'""",
            (encode(evaluation), encode(analysis), *candidate.key(), ident))
        if written.rowcount != 1:
            raise ValueError("Ambiguous trial measurement or existing evaluation")
