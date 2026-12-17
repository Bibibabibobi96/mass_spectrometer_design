"""Persist sealed point records and bind a candidate to its actual reservation."""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

from .index import decode, encode, read_index, snapshot, transaction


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
        raise ValueError("工作点链与封存输入不符")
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
                raise ValueError("工作点链与封存输入不符")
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


def candidate_attempts(root, search, upstream, *, kind):
    """Keep broken bindings visible. A newer attempt with the same key cannot replace one."""
    with read_index(root) as db:
        rows = db.execute("""
            SELECT c.parameters, a.id, a.status, c.analysis FROM candidates c
            LEFT JOIN attempts a ON a.id=c.attempt AND a.method=c.method
            AND a.kind=c.kind AND a.kind=? AND a.key=c.request_key AND a.upstream IS ?
            WHERE c.search=? ORDER BY c.rowid""", (kind, upstream, search)).fetchall()
    return [(decode(params), ident, status, json.loads(data) if ident and data else None)
            for params, ident, status, data in rows]


def record_analysis(root, search, parameters, ident, analysis):
    with transaction(root) as db:
        updated = db.execute("""UPDATE candidates SET analysis=?
            WHERE search=? AND parameters=? AND attempt=? AND analysis IS NULL
            AND EXISTS (SELECT 1 FROM attempts a WHERE a.id=candidates.attempt AND a.status='published'
                        AND a.method=candidates.method AND a.kind=candidates.kind AND a.key=candidates.request_key)""",
            (encode(analysis), search, encode(parameters), ident))
        if updated.rowcount != 1:
            raise ValueError("候选测量无法唯一对应试次")
