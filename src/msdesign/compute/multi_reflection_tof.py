"""按封存输入推进 MR 工作点。阶段窗口不参与工况身份。"""
from dataclasses import dataclass
from hashlib import sha256
import json

from ..store.index import transaction
from ..store.assets import asset

STAGES = ("oa_focus","mirror","drift_period","first_prism","second_prism","stripe_focus","detector_measurement")


@dataclass(frozen=True)
class Point:
    ref: str
    stage: str
    parent: str | None
    inputs: dict
    result: dict


def _encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)


def _digest(obj):
    return sha256(_encode(obj).encode()).hexdigest()


def read_point(root, ref):
    """冷读指定链。任何祖先缺失、失配或损坏均不触发飞行。"""
    point = None
    with transaction(root) as db:
        while ref:
            row = db.execute("SELECT * FROM points WHERE ref=?", (ref,)).fetchone()
            if row is None:
                raise KeyError(ref)
            data = Point(ref,row["stage"],row["parent"],json.loads(row["inputs"]),json.loads(row["result"]))
            if point is None:
                point, index = data, STAGES.index(data.stage)
            if (index < 0 or data.stage != STAGES[index] or data.inputs != point.inputs
                    or row["contract"] != _digest(data.inputs)
                    or ref != _digest([row["contract"],data.stage,data.parent,data.result])):
                raise ValueError("工作点链与封存输入不符")
            if data.result.get("attempt"):
                path = root / data.result["attempt"]
                if not (path/"fly_completed").is_file():
                    raise FileNotFoundError(path)
            ref, index = data.parent, index-1
    if point is None or index != -1:
        raise ValueError("工作点前置不完整")
    return point


def operating_point(problem=None, *, run, resume=None, start_from=None, stop_after=None, measure=None):
    """problem 为解析后的纯数据。measure 仅在需要新测量时由研究方显式传入。"""
    parent = read_point(run.root,resume) if resume else None
    inputs = {} if parent is None else parent.inputs.copy()
    inputs.update(problem or {})
    inputs = json.loads(_encode(inputs))
    if not inputs or (parent and inputs != parent.inputs):
        raise ValueError("续算不能更换工况或扩大预算")
    contract = _digest(inputs)
    start = STAGES.index(parent.stage)+1 if parent else 0
    end = STAGES.index(stop_after) if stop_after else len(STAGES)-1
    if start_from and STAGES.index(start_from) != start:
        raise ValueError("起点缺少匹配的直接前置")
    if end < start-int(parent is not None) or (start_from and end < start):
        raise ValueError("阶段窗口倒置")
    for stage in STAGES[start:end+1]:
        prev = parent.ref if parent else None
        with transaction(run.root) as db:
            row = db.execute("SELECT ref FROM points WHERE contract=? AND stage=?", (contract,stage)).fetchone()
        if row:
            parent = read_point(run.root,row[0])
            if parent.parent != prev:
                raise ValueError("工作点分叉")
            continue
        if measure is None:
            raise ValueError(f"{stage} 尚无结果，须指定测量技术")
        result = measure(stage,inputs,parent,run)
        if not result["valid"] or not result["accepted"]:
            raise ValueError(f"{stage} 未获可用测量，最后前置 {prev}: {result}")
        if result.get("attempt"):
            asset(run.root,result["attempt"])
        ref = _digest([contract,stage,prev,result])
        with transaction(run.root) as db:
            db.execute("INSERT INTO points VALUES(?,?,?,?,?,?)",
                       (ref,contract,stage,prev,_encode(inputs),_encode(result)))
        parent = read_point(run.root,ref)
    return parent
