from dataclasses import replace
import sys

import pytest

from msdesign.adapters.simion.regional import response_settings_v
from msdesign.compute.dual_stripe_mr_tof import tuning as proposals
from msdesign.assemblies.models.prism_injection import prism_response_weights
from msdesign.compute.dual_stripe_mr_tof import tune_prism
from msdesign.execution import Run
from msdesign.invocations.operation import Evidence, Files, Operation


@pytest.mark.parametrize("old,active", [((500, 20), (0, 1)), ((90, 20), (1,))])
def test_spent_seed_cannot_fallback_outside_constraints(old, active):
    policy = proposals.PrismPolicy((10, 20), ((1, 100), (1, 100)), 5, active)
    history = [proposals.PrismTrial(old, "old", "valid", .002, .01),
               proposals.PrismTrial((10, 20), "current", "truncated")]
    target = proposals.PrismTarget(0, 0, .0001, .001)
    decision = proposals.choose_prism_trial(target, policy, history, field_id="current")
    assert decision.action == "stop"
    assert decision.reason == "no_distinct_voltage"


@pytest.mark.parametrize("status", ["truncated", "invalid"])
def test_spent_probe_preserves_first_fit_and_float64_voltage(status):
    policy = proposals.PrismPolicy((10, 20), ((1, 100), (1, 100)), 5)
    target = proposals.PrismTarget(0, 0, .0001, .001)
    first = proposals.PrismTrial((10, 20), "current", "valid", .002, .01)
    def select(history):
        return proposals.choose_prism_trial(target, policy, history, field_id="current")
    probe = select([first])
    assert probe == select([replace(first, voltages_v=(10., 20.))])
    spent = proposals.PrismTrial(probe.voltages_v, "current", status)
    decision = select([first, spent])
    assert (decision.action, decision.flights, decision.fit_points) == ("fly", 2, 1)
    assert 10 < decision.voltages_v[0] < probe.voltages_v[0]
    assert decision.voltages_v[1] == 20


def test_response_mapping_checks_physical_electrodes_and_polarity():
    base = dict.fromkeys(map(str, range(20)), 0.)
    base["15"] = 200
    axis1 = base | {"15": 202}
    axis2 = base | {"16": -188.52240778933174}
    basis = dict(phase="steady", axes=["15", "16"], voltages=[base, axis1, axis2])
    pair = 215.25287172805082, -201.58302392270267
    settings = [-76957.14716796936, 76264.3586402541, 10692.78852771527]
    from research.compact_mr.archive import historical_prism_basis

    def weights(values, instance="first", charge=1):
        baseline, endpoints = historical_prism_basis(basis, instance="first")
        return prism_response_weights(values, reference_charge_state=charge,
                                      channels=((instance, "P1"), (instance, "P2")),
                                      baseline_v=baseline, endpoints_v=dict(reversed(endpoints.items())))

    with pytest.raises(ValueError, match="installed"):
        weights(pair, instance="second")
    for bad in (dict(basis, axes=["16", "15"]), dict(basis, phase="switch")):
        with pytest.raises(ValueError, match="steady"):
            historical_prism_basis(bad, instance="first")
    baseline, endpoints = historical_prism_basis(basis, instance="first")
    assert set(endpoints) == {("first", "P1"), ("first", "P2")}
    assert baseline["first", "P1"] == 200

    assert sum(weights(pair)) == pytest.approx(1.)
    assert weights(pair, charge=2) == pytest.approx(weights(pair))
    assert response_settings_v(weights(pair), settings_v=settings) == pytest.approx(settings)
    with pytest.raises(ValueError, match="polarity"):
        weights(pair[::-1])
    with pytest.raises(ValueError, match="settings"):
        response_settings_v(weights((pair[0]+1, pair[1])), settings_v=settings)
    axis2["7"] = 1
    with pytest.raises(ValueError, match="wrong electrode"):
        weights(pair)


def test_named_tune_recovers_analysis_and_reuses_result(tmp_path, monkeypatch):
    # Only Python writes the trial marker. Resume does not use native software.
    run = Run(tmp_path, limits={"fly": 5, "solve": 0})
    target = proposals.PrismTarget(0, 0, .0001, .001)
    policy = proposals.PrismPolicy((10, 20), ((1, 100), (1, 100)), 5)
    calls = []

    def key(pair):
        return str(pair)

    def fly(scope, pair):
        calls.append(("fly", pair))
        def prepare(work):
            return [sys.executable, "-c", """from pathlib import Path
Path('fly_started').write_bytes(b'started\\n')
Path('fly_completed').write_bytes(b'completed\\n')
Path('trajectory.jsonl').write_bytes(b'test data')
"""]
        return scope.send(Operation(method="fixture", kind="fly", key=key(pair), prepare=prepare, exclusive=(), check_inputs=lambda: None,
                         observe=lambda *_: Evidence(True, "fly", 1), collect=lambda _: Files(("trajectory.jsonl",))))

    submit = run.submit
    def interrupt(*args, **kwargs):
        submit(*args, **kwargs)
        raise RuntimeError("interrupted after flight")

    def analyze(pair, work):
        calls.append(("analyze", pair))
        offset = .002 if pair == policy.seed_v else 0
        return proposals.PrismTrial(pair, "field", "valid", offset, 0), {"attempt": work.name}

    def control():
        return tune_prism(target, policy, run=run, field_id="field", upstream="p1",
                          fly=fly, analyze=analyze)

    with pytest.raises(ValueError, match="submitted candidate"):
        tune_prism(target, policy, run=run, field_id="field", upstream="p1",
                   fly=lambda scope, pair: tmp_path/"unbound", analyze=analyze)
    monkeypatch.setattr(run, "submit", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        control()
    monkeypatch.setattr(run, "submit", submit)
    decision, result = control()
    assert (decision.action, decision.flights, decision.fit_points) == ("qualified", 2, 2)
    from msdesign.store.assets import asset
    trajectory = asset(run.root, result["attempt"], kind="fly") / "trajectory.jsonl"
    assert trajectory.is_file()
    assert [action for action, _ in calls] == ["fly", "analyze", "fly", "analyze"]
    policy = replace(policy, max_flights=7)
    assert control() == (decision, result)
    assert len(calls) == 4
    from msdesign.store.index import transaction
    with pytest.raises(TypeError):
        result["attempt"] = "elsewhere"
    # A new target can use a previous observation, with no second launch or analysis.
    changed = replace(target, position_m=.002)
    revised, previous = tune_prism(changed, policy, run=run, field_id="field", upstream="p1",
                                   fly=fly, analyze=analyze)
    assert revised.action == "qualified" and revised.voltages_v == policy.seed_v
    assert (revised.flights, revised.fit_points) == (0, 1)
    assert previous["attempt"] != result["attempt"]
    assert len(calls) == 5 and calls[-1] == ("fly", policy.seed_v)  # Only the request was built.
    with transaction(tmp_path) as db:
        assert db.execute("SELECT COUNT(*), SUM(charge) FROM attempts").fetchone()[:] == (2, 2)
        assert db.execute("SELECT SUM(reused) FROM candidates").fetchone()[0] == 1
        db.execute("UPDATE candidates SET request_key='other' WHERE attempt=?", (result["attempt"],))
    assert control()[0].reason == "execution_unknown"
    assert len(calls) == 5
    with transaction(tmp_path) as db:
        db.execute("UPDATE candidates SET request_key=? WHERE attempt=?",
                   (key(decision.voltages_v), result["attempt"]))
    trajectory.write_bytes(b"changed")
    with pytest.raises(ValueError, match="(?i)Original result changed"):
        control()
    assert len(calls) == 5


def test_rejected_prism_reservation_creates_no_phantom_candidate(tmp_path):
    from msdesign.execution.runner import _admit
    from msdesign.store.index import reserve, transaction

    run = Run(tmp_path, limits={"fly": 1, "solve": 0})
    target = proposals.PrismTarget(0,0,.001,.001)
    policy = proposals.PrismPolicy((10,20), ((1,100),(1,100)), 1)

    def prepare(work):
        raise ValueError("fixture stopped before launch")

    def control():
        return tune_prism(target,policy,run=run,field_id="field",upstream="p1",
                          fly=lambda scope, pair: scope.send(replace(pending, kind="fly", key=str(pair))), analyze=None)

    pending = Operation(method="fixture", kind="read", key="pending", prepare=prepare, exclusive=(), check_inputs=lambda: None,
                        observe=lambda *_: Evidence(False), collect=lambda _: Files(("signal",)))
    ident, _ = reserve(tmp_path, "fixture", "read", "pending", None, fresh=False, admit=_admit)
    with pytest.raises(RuntimeError):
        control()
    with transaction(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0
    run.reconcile(ident, pending, started=False,evidence="fixture did not start")
    with pytest.raises(ValueError,match="fixture stopped"):
        control()
    decision, _ = control()
    assert decision.flights == 0
    assert decision.reason == "previous_admission_failed"
