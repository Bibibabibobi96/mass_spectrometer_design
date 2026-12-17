"""Persist sealed point records and bind a candidate to its actual reservation."""

from dataclasses import dataclass
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Mapping

from .index import read_index, transaction


def encode(value):
    def plain(item):
        if isinstance(item, MappingProxyType):
            return dict(item)
        raise TypeError(type(item))

    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=plain)


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


def snapshot(value):
    """Own a read-only copy in exactly the representation that will survive a cold read."""
    return _freeze(json.loads(encode(value)))


@dataclass(frozen=True)
class Point:
    ref: str
    stage: str
    parent: str | None
    inputs: Mapping
    result: Mapping


def _decode(row):
    inputs, result = (_freeze(json.loads(row[k])) for k in ("inputs", "result"))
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


def candidate_attempts(root, search, upstream):
    """Only the bound Fly can supply evidence, even if a newer Fly has the same key."""
    with read_index(root) as db:
        rows = db.execute("""
            SELECT c.voltages, a.id, a.status, c.analysis FROM prism_candidates c
            LEFT JOIN attempts a ON a.id=c.attempt
            AND a.kind='fly' AND a.key=c.flight_key AND a.upstream IS ?
            WHERE c.search=? ORDER BY c.rowid""", (upstream, search)).fetchall()
    return [(tuple(json.loads(volts)), ident, status, json.loads(data) if data else None)
            for volts, ident, status, data in rows]


def candidate_binding(search, key, pair):
    """Attach the candidate in the same transaction that reserves or reuses its flight."""
    values = encode(pair)

    def bind(db, ident):
        db.execute("INSERT OR IGNORE INTO prism_candidates VALUES(?,?,?,?,NULL)", (search, key, values, ident))
        bound = db.execute("SELECT attempt,voltages FROM prism_candidates WHERE search=? AND flight_key=?",
                           (search, key)).fetchone()
        if tuple(bound) != (ident, values):
            raise ValueError("候选已绑定到其他试次")

    return bind


def record_analysis(root, search, pair, ident, analysis):
    with transaction(root) as db:
        updated = db.execute("""UPDATE prism_candidates SET analysis=?
            WHERE search=? AND voltages=? AND attempt=? AND analysis IS NULL""",
            (encode(analysis), search, encode(pair), ident))
        if updated.rowcount != 1:
            raise ValueError("候选测量无法唯一对应试次")
