"""按封存输入推进 MR 工作点。阶段窗口不参与工况身份。"""
from dataclasses import dataclass
from hashlib import sha256
import json

from ..store.index import read_index, transaction
from ..store.assets import asset
from pathlib import Path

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


def _point_from_row(row):
    data = Point(row["ref"],row["stage"],row["parent"],json.loads(row["inputs"]),json.loads(row["result"]))
    legacy = row["contract"] == _digest(data.inputs)
    if ((not legacy and row["contract"] != _digest([data.parent,data.inputs]))
            or data.ref != _digest([row["contract"],data.stage,data.parent,data.result])):
        raise ValueError("工作点链与封存输入不符")
    return data, legacy


def _read_chain(root, ref):
    chain = []
    with read_index(root) as db:
        while ref:
            row = db.execute("SELECT * FROM points WHERE ref=?", (ref,)).fetchone()
            if row is None:
                raise KeyError(ref)
            data, legacy = _point_from_row(row)
            if not chain:
                index = STAGES.index(data.stage)
            if (index < 0 or data.stage != STAGES[index]
                    or (legacy and chain and previous_legacy
                        and data.inputs != chain[-1].inputs)):
                raise ValueError("工作点链与封存输入不符")
            chain.append(data)
            previous_legacy = legacy
            ref, index = data.parent, index-1
    if not chain or index != -1:
        raise ValueError("工作点前置不完整")
    return chain


def read_point(root, ref):
    """冷读指定链。任何祖先缺失、失配或损坏均不触发飞行。"""
    return _read_chain(root,ref)[0]


def _check_prerequisite(run, chain, checked, *, identify, verify_inputs=True):
    """历史摘要仍可读。续算只接受对应代次、已发布且原始记录完好的前置。"""
    root = run.root
    for current in chain:
        attempt = current.result.get("attempt")
        if not attempt or attempt in checked:
            continue
        try:
            asset(root,attempt,kind="fly")
            if not verify_inputs:
                checked.add(attempt)
                continue
            paths = current.result.get("dependencies",{})
            if current.result.get("mode")=="native" and not paths:
                # 旧工作点保持原引用，只承认经原生文件独立复核并补登的输入。
                with read_index(root) as db:
                    proof = db.execute("SELECT evidence FROM attempts WHERE id=?",(attempt,)).fetchone()[0]
                if not proof or not proof.startswith("{"):
                    raise ValueError("缺少该代原生输入绑定")
                paths = json.loads(proof).get("dependencies",{})
                if not paths or current.result["field"] not in paths:
                    raise ValueError("缺少对应场的复核记录")
            for path, digest in paths.items():
                if (identify(path) if Path(path).is_file() else None)!=digest:
                    raise ValueError(f"前置输入已变更 {path}")
        except (OSError,ValueError) as error:
            raise ValueError(f"{current.stage} 不能续算，最后前置 {current.parent}。核对原件再补提取。{error}") from error
        checked.add(attempt)


def operating_point(problem=None, *, run, resume=None, start_from=None, stop_after=None,
                    measure=None, stage_inputs=None, check_inputs=None, offline_stage=None,
                    identify=None):
    """problem 为解析后的纯数据。measure 仅在需要新测量时由研究方显式传入。"""
    chain = list(reversed(_read_chain(run.root,resume))) if resume else []
    parent = chain[-1] if chain else None
    start = STAGES.index(parent.stage)+1 if parent else 0
    end = STAGES.index(stop_after) if stop_after else len(STAGES)-1
    offline = offline_stage is not None and start == end == STAGES.index(offline_stage)
    if stage_inputs is None:
        inputs = {} if parent is None else parent.inputs.copy()
        inputs.update(problem or {})
        inputs = json.loads(_encode(inputs))
        if not inputs or (parent and inputs != parent.inputs):
            raise ValueError("续算不能更换工况或扩大预算")
    elif parent and problem is not None:
        for point in chain:
            options = {"sealed": point.inputs} if offline else {}
            expected = json.loads(_encode(stage_inputs(point.stage,problem,run,**options)))
            if point.inputs != expected and not (check_inputs and check_inputs(point,expected)):
                raise ValueError(f"{point.stage} 前置工况已改变 {point.ref}")
    if start_from and STAGES.index(start_from) != start:
        raise ValueError("起点缺少匹配的直接前置")
    if end < start-int(parent is not None) or (start_from and end < start):
        raise ValueError("阶段窗口倒置")
    checked = set()
    identify = run.fingerprint if identify is None else identify
    if parent and end>=start:
        _check_prerequisite(run,chain[-1:] if offline else chain,checked,identify=identify,
                            verify_inputs=not offline)
    for stage in STAGES[start:end+1]:
        prev = parent.ref if parent else None
        if stage_inputs is not None:
            inputs = json.loads(_encode(stage_inputs(stage,problem,run)))
        contract = _digest(inputs if stage_inputs is None else [prev,inputs])
        with read_index(run.root) as db:
            row = db.execute("SELECT * FROM points WHERE contract=? AND stage=?", (contract,stage)).fetchone()
        if row:
            parent, _ = _point_from_row(row)
            if parent.parent != prev:
                raise ValueError("工作点分叉")
            chain.append(parent)
            _check_prerequisite(run,[parent],checked,identify=identify,verify_inputs=not offline)
            continue
        if measure is None:
            raise ValueError(f"{stage} 尚无结果，须指定测量技术")
        result = measure(stage,inputs,parent,run)
        if not result["valid"] or not result["accepted"]:
            raise ValueError(f"{stage} 未获可用测量，最后前置 {prev}: {result}")
        if result.get("attempt") and result["attempt"] not in checked:
            asset(run.root,result["attempt"],kind="fly")
            checked.add(result["attempt"])
        result = json.loads(_encode(result))
        ref = _digest([contract,stage,prev,result])
        with transaction(run.root) as db:
            db.execute("INSERT INTO points VALUES(?,?,?,?,?,?)",
                       (ref,contract,stage,prev,_encode(inputs),_encode(result)))
        parent = Point(ref,stage,prev,inputs,result)
        chain.append(parent)
    return parent


def tune_prism(target, policy, *, run, field_id, upstream, request, fly, analyze):
    """Run a bounded prism search, recovering recorded flights before proposing another.

    request constructs one native request per candidate. fly binds the
    candidate and attempt in the same reservation transaction.
    """
    from dataclasses import asdict, replace
    from ..components.multi_reflection_tof.prism import PrismTrial, choose_prism_trial
    from ..store.assets import publish

    search = _digest([upstream, field_id, asdict(target), asdict(policy)])
    with transaction(run.root) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS prism_candidates(
            search TEXT, flight_key TEXT, voltages TEXT, attempt TEXT, analysis TEXT,
            PRIMARY KEY(search,flight_key))""")

    verified = set()
    while True:
        trials, attempts, results = [], {}, {}
        blocked_admission = False
        with transaction(run.root) as db:
            candidates = db.execute(
                "SELECT * FROM prism_candidates WHERE search=? ORDER BY rowid", (search,)).fetchall()
            for candidate in candidates:
                pair = tuple(json.loads(candidate["voltages"]))
                if candidate["attempt"] is None:
                    # Older candidates were written before reservation.
                    row = db.execute("""SELECT id,status FROM attempts
                        WHERE kind='fly' AND key=? AND upstream IS ? ORDER BY rowid DESC LIMIT 1""",
                        (candidate["flight_key"], upstream)).fetchone()
                    if row is None:
                        continue
                else:
                    row = db.execute("""SELECT id,status FROM attempts
                        WHERE id=? AND kind='fly' AND key=? AND upstream IS ?""",
                        (candidate["attempt"], candidate["flight_key"], upstream)).fetchone()
                state = "unknown" if row is None else row["status"]
                if state in ("finished", "published"):
                    attempts[pair] = row["id"], state
                    if candidate["attempt"] == row["id"] and candidate["analysis"]:
                        trial, result = json.loads(candidate["analysis"])
                        trials.append(PrismTrial(**(trial | {"voltages_v": pair})))
                        results[pair] = result
                        continue
                    state = "flown"
                elif state == "failed":
                    state = "invalid"
                elif state == "not_started":
                    blocked_admission = True
                else:
                    state = "unknown"
                trials.append(PrismTrial(pair, field_id, state))

        for pair in results:
            ident, _ = attempts[pair]
            if ident not in verified:
                asset(run.root, ident, kind="fly")
                verified.add(ident)
        decision = choose_prism_trial(target, policy, trials, field_id=field_id)
        pair = decision.voltages_v
        if decision.action == "analyze":
            ident, state = attempts[pair]
            work = publish(run.root, ident) if state == "finished" else asset(run.root, ident, kind="fly")
            trial, result = analyze(pair, work)
            verified.add(ident)
            if (trial.voltages_v != pair or trial.field_id != field_id
                    or trial.status not in ("valid", "truncated", "invalid")
                    or result.get("attempt") != ident):
                raise ValueError("prism analysis disagrees with the recorded attempt")
            with transaction(run.root) as db:
                db.execute("""UPDATE prism_candidates SET attempt=?, analysis=?
                    WHERE search=? AND voltages=?""", (ident, _encode([asdict(trial), result]),
                                                       search, _encode(pair)))
            continue
        if decision.action != "fly":
            return decision, results.get(pair)
        if blocked_admission:
            return replace(decision, action="stop", reason="previous_admission_failed"), None
        native_request = request(pair)
        flight_key = native_request[0]

        def on_reserve(db, ident):
            db.execute("""INSERT INTO prism_candidates VALUES(?,?,?,?,NULL)
                ON CONFLICT(search,flight_key) DO UPDATE SET attempt=excluded.attempt
                WHERE prism_candidates.attempt IS NULL""",
                (search, flight_key, _encode(pair), ident))
            bound = db.execute("""SELECT attempt,voltages FROM prism_candidates
                WHERE search=? AND flight_key=?""", (search,flight_key)).fetchone()
            if tuple(bound) != (ident, _encode(pair)):
                raise ValueError("候选已绑定到其他试次")

        fly(pair,native_request,on_reserve)
