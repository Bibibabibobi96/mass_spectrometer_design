"""按封存输入推进 MR 工作点。阶段窗口不参与工况身份。"""
from dataclasses import asdict, replace
import json
from pathlib import Path

from ..store.assets import asset, published_asset
from ..store.index import Candidate, snapshot
from ..store.workpoints import (
    candidate_attempts, digest, find_point, point_chain, record_analysis, record_point,
)

STAGES = ("oa_focus","mirror","drift_period","first_prism","second_prism","stripe_focus","detector_measurement")


def _read_chain(root, ref):
    chain = point_chain(root, ref)
    if not chain or tuple(p.stage for p in reversed(chain)) != STAGES[:len(chain)]:
        raise ValueError("工作点前置不完整或阶段顺序不符")
    return chain


def read_point(root, ref):
    """冷读指定链。任何祖先缺失、失配或损坏均不触发飞行。"""
    return _read_chain(root,ref)[0]


def _check_prerequisite(root, chain, checked, *, identify, verify_inputs=True):
    """历史摘要仍可读。续算只接受对应代次、已发布且原始记录完好的前置。"""
    for current in chain:
        attempt = current.result.get("attempt")
        if not attempt or attempt in checked:
            continue
        try:
            work, proof = published_asset(root, attempt, kind="fly")
            if not verify_inputs:
                checked[attempt] = work
                continue
            paths = current.result.get("dependencies",{})
            if current.result.get("mode")=="native" and not paths:
                # 旧工作点保持原引用，只承认经原生文件独立复核并补登的输入。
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
        checked[attempt] = work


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
        inputs = snapshot(inputs)
        if not inputs or (parent and inputs != parent.inputs):
            raise ValueError("续算不能更换工况或扩大预算")
    elif parent and problem is not None:
        for point in chain:
            options = {"sealed": point.inputs} if offline else {}
            expected = snapshot(stage_inputs(point.stage, problem, **options))
            if point.inputs != expected and not (check_inputs and check_inputs(point,expected)):
                raise ValueError(f"{point.stage} 前置工况已改变 {point.ref}")
    if start_from and STAGES.index(start_from) != start:
        raise ValueError("起点缺少匹配的直接前置")
    if end < start-int(parent is not None) or (start_from and end < start):
        raise ValueError("阶段窗口倒置")
    checked = {}
    identify = run.inputs.identify if identify is None else identify
    if parent and end>=start:
        _check_prerequisite(run.root,chain[-1:] if offline else chain,checked,identify=identify,
                            verify_inputs=not offline)
    for stage in STAGES[start:end+1]:
        prev = parent.ref if parent else None
        if stage_inputs is not None:
            inputs = snapshot(stage_inputs(stage, problem))
        contract = digest(inputs if stage_inputs is None else [prev,inputs])
        cached = find_point(run.root, contract, stage)
        if cached is not None:
            parent = cached
            if parent.parent != prev:
                raise ValueError("工作点分叉")
            chain.append(parent)
            _check_prerequisite(run.root,[parent],checked,identify=identify,verify_inputs=not offline)
            continue
        if measure is None:
            raise ValueError(f"{stage} 尚无结果，须指定测量技术")
        previous_work = checked.get(parent.result.get("attempt")) if parent else None
        result = measure(stage, inputs, parent, previous_work)
        if not result["valid"] or not result["accepted"]:
            raise ValueError(f"{stage} 未获可用测量，最后前置 {prev}: {result}")
        ident = result.get("attempt")
        if ident and ident not in checked:
            checked[ident] = asset(run.root, ident, kind="fly")
        parent = record_point(run.root, contract, stage, prev, inputs, result)
        chain.append(parent)
    return parent


def tune_prism(target, policy, *, run, field_id, upstream, request, analyze):
    """Run a bounded prism search, recovering recorded flights before proposing another.

    Bind the candidate and attempt in the same reservation transaction.
    """
    from ..components.multi_reflection_tof.prism import PrismTrial, choose_prism_trial
    from ..store.assets import publish

    controls = asdict(policy)
    del controls["max_flights"]  # An adjusted limit cannot erase a measured candidate or its cost.
    search = digest([upstream, field_id, asdict(target), controls])

    def check_trial(trial, result, pair, ident):
        if (trial.voltages_v != pair or trial.field_id != field_id
                or trial.status not in ("valid", "truncated", "invalid")
                or result.get("attempt") != ident):
            raise ValueError("候选分析与试次或工况不符")

    verified = set()
    while True:
        trials, attempts, results = [], {}, {}
        blocked_admission = False
        for pair, ident, state, analysis in candidate_attempts(run.root, search, upstream, kind="fly"):
            if state in ("finished", "published"):
                attempts[pair] = ident, state
                if analysis is not None:
                    trial, result = analysis
                    trial = PrismTrial(**trial)
                    check_trial(trial, result, pair, ident)
                    trials.append(trial)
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
            check_trial(trial, result, pair, ident)
            record_analysis(run.root, search, pair, ident, [asdict(trial), result])
            continue
        if decision.action != "fly":
            return decision, results.get(pair)
        if blocked_admission:
            return replace(decision, action="stop", reason="previous_admission_failed"), None
        native_request = request(pair)
        if native_request.kind != "fly":
            raise ValueError("棱镜候选只接受追踪请求")
        run.submit(native_request, upstream=upstream, candidate=Candidate(search, pair))
