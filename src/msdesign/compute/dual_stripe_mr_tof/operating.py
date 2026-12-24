"""Advance MR operating point from sealed inputs, independent of stage window."""
from dataclasses import asdict, replace

from ...assemblies.models.prism_injection import HANDOFF_METHOD, MissingHandoff, measure_prism_handoff
from ...store.assets import Inputs, asset, published_asset, reconciled_inputs, verify_inputs
from ...store.index import Candidate, snapshot
from ...store.workpoints import (
    candidate_attempts, digest, find_point, point_chain, record_analysis, record_point,
)
from ..flight import extract
from .tuning import PrismTrial, choose_prism_trial

STAGES = ("oa_focus","mirror","drift_period","first_prism","second_prism","stripe_focus","detector_measurement")


def _read_chain(root, ref):
    chain = point_chain(root, ref)
    if not chain or tuple(p.stage for p in reversed(chain)) != STAGES[:len(chain)]:
        raise ValueError("Incomplete or misordered operating point prerequisites")
    return chain


def read_point(root, ref):
    """Cold-read a chain. Missing, mismatched or damaged ancestors never trigger flight."""
    return _read_chain(root,ref)[0]


def _check_prerequisite(root, chain, checked, *, identify, offline):
    """Read historical summaries. Resume only from matching published prerequisites with intact originals."""
    for current in chain:
        attempt = current.result.get("attempt")
        if not attempt or attempt in checked:
            continue
        try:
            work, proof = published_asset(root, attempt, kind="fly")
            if offline:
                checked[attempt] = work
                continue
            paths = current.result.get("dependencies",{})
            if current.result.get("mode") == "native":
                # Keep historical references and accept only independently verified native inputs.
                paths = paths or reconciled_inputs(proof)
                if not paths.get(current.result.get("field")):
                    raise ValueError("Missing field verification record")
            verify_inputs(paths, identify=identify)
        except (OSError,ValueError) as error:
            raise ValueError(f"Cannot resume {current.stage} after {current.parent}. Check originals before extraction. {error}") from error
        checked[attempt] = work


def operating_point(problem=None, *, root, resume=None, start_from=None, stop_after=None,
                    measure=None, stage_inputs=None, check_inputs=None, offline_stage=None,
                    identify=None):
    """Supply resolved problem data. Pass measure explicitly only for new measurements."""
    chain = list(reversed(_read_chain(root,resume))) if resume else []
    parent = chain[-1] if chain else None
    start = STAGES.index(parent.stage)+1 if parent else 0
    end = STAGES.index(stop_after) if stop_after else len(STAGES)-1
    offline = offline_stage is not None and start == end == STAGES.index(offline_stage)
    if stage_inputs is None:
        inputs = {} if parent is None else parent.inputs.copy()
        inputs.update(problem or {})
        inputs = snapshot(inputs)
        if not inputs or (parent and inputs != parent.inputs):
            raise ValueError("Cannot change conditions or increase budget on resume")
    elif parent and problem is not None:
        for point in chain:
            options = {"sealed": point.inputs} if offline else {}
            expected = snapshot(stage_inputs(point.stage, problem, **options))
            if point.inputs != expected and not (check_inputs and check_inputs(point,expected)):
                raise ValueError(f"Prerequisite changed for {point.stage} at {point.ref}")
    if start_from and STAGES.index(start_from) != start:
        raise ValueError("Missing matching direct prerequisite at start")
    if end < start-int(parent is not None) or (start_from and end < start):
        raise ValueError("Reversed stage window")
    checked = {}
    identify = Inputs(root).identify if identify is None else identify
    if parent and end>=start:
        _check_prerequisite(root,chain[-1:] if offline else chain,checked,identify=identify,
                            offline=offline)
    for stage in STAGES[start:end+1]:
        prev = parent.ref if parent else None
        if stage_inputs is not None:
            inputs = snapshot(stage_inputs(stage, problem))
        contract = digest(inputs if stage_inputs is None else [prev,inputs])
        cached = find_point(root, contract, stage)
        if cached is not None:
            parent = cached
            if parent.parent != prev:
                raise ValueError("Forked operating point")
            chain.append(parent)
            _check_prerequisite(root,[parent],checked,identify=identify,offline=offline)
            continue
        if measure is None:
            raise ValueError(f"No {stage} result, specify measurement method")
        previous_work = checked.get(parent.result.get("attempt")) if parent else None
        result = measure(stage, inputs, parent, previous_work)
        if not result["valid"] or not result["accepted"]:
            raise ValueError(f"No usable {stage} measurement after {prev} at {result}")
        ident = result.get("attempt")
        if ident and ident not in checked:
            checked[ident] = asset(root, ident, kind="fly")
        parent = record_point(root, contract, stage, prev, inputs, result)
        chain.append(parent)
    return parent


def evaluate_prism(work, source, *, reader, planes, reference_id, handoff, voltages_v, field_id):
    """Measure a recorded P2 candidate. A missing passage is evidence, a bad input is an error."""
    row, = source.rows_for([reference_id], coverage="subset")
    tracks = reader.read_trajectories(work, source, trial=work.name)
    observation = extract(work, source, planes, reader=reader, tracks=tracks)
    try:
        entry = measure_prism_handoff(tracks.tracks[row], stage="second_prism", **handoff)
    except MissingHandoff as exc:
        return PrismTrial(voltages_v, field_id, "invalid"), observation, dict(valid=False, reason=str(exc))
    trial = PrismTrial(voltages_v, field_id, "valid", entry.turn_y_m, entry.angle_rad)
    return trial, observation, asdict(entry)


def tune_prism(target, policy, *, run, field_id, upstream, fly, analyze):
    """Run a bounded prism search, recovering recorded flights before proposing another.

    Bind the candidate and attempt in the same reservation transaction.
    """
    controls = asdict(policy)
    del controls["max_flights"]  # An adjusted limit cannot erase a measured candidate or its cost.
    search = digest([upstream, field_id, asdict(target), controls])
    evaluation = (HANDOFF_METHOD, field_id, upstream)

    def check_trial(trial, result, pair, ident):
        if (trial.voltages_v != pair or trial.field_id != field_id
                or trial.status not in ("valid", "truncated", "invalid")
                or result.get("attempt") != ident):
            raise ValueError("Candidate analysis mismatches trial or conditions")

    verified = {}
    submitted = None
    while True:
        trials, attempts, results = [], {}, {}
        blocked_admission = False
        rows = candidate_attempts(run.root, search, evaluation=evaluation)
        for row in rows:
            pair = row.candidate.parameters
            ident, state, analysis = row.attempt, row.status, row.analysis
            if row.kind != "fly" or row.upstream != upstream or row.candidate.case is not None:
                raise ValueError("Prism trial stage mismatch")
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
            elif state == "not_started" or state == "failed" and row.starts == 0:
                state = "not_started"
                blocked_admission = True
            elif state == "failed":
                state = "invalid"
            else:
                state = "unknown"
            trials.append(PrismTrial(pair, field_id, state))

        if submitted is not None:
            pair, work = submitted
            if attempts.get(pair) != (work.name, "published") or work != asset(run.root, work.name, kind="fly"):
                raise ValueError("Motion result does not match the submitted candidate")
            verified[work.name] = work
            submitted = None
        for pair in results:
            ident, _ = attempts[pair]
            if ident not in verified:
                verified[ident] = asset(run.root, ident, kind="fly")
        decision = choose_prism_trial(target, policy, trials, field_id=field_id,
                                      reused=sum(row.reused for row in rows))
        pair = decision.voltages_v
        if decision.action == "analyze":
            ident, state = attempts[pair]
            if ident not in verified:
                verified[ident] = (run.publish_finished(ident, kind="fly") if state == "finished"
                                   else asset(run.root, ident, kind="fly"))
            trial, result = analyze(pair, verified[ident])
            check_trial(trial, result, pair, ident)
            record_analysis(run.root, Candidate(search, pair), ident, [asdict(trial), result],
                            evaluation=evaluation)
            continue
        if decision.action != "fly":
            return decision, results.get(pair)
        if blocked_admission:
            return replace(decision, action="stop", reason="previous_admission_failed"), None
        scope = run.scope("fly", upstream=upstream, candidate=Candidate(search, pair))
        submitted = pair, fly(scope, pair)
