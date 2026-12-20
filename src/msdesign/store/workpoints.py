"""Persist sealed point records and bind a candidate to its actual reservation."""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

from .index import Candidate, decode, encode, read_index, snapshot, transaction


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
