"""Research archive contracts. All writes use isolated, disposable evidence."""
from dataclasses import replace
import json
import shutil
from time import time

import pytest

from msdesign.execution import maintenance as m, ownership
from msdesign.store.archives import Evidence, Inline, Use, check_archive, inspect_archive, select
from msdesign.store.index import batch_id, initialize, operation_status, read_index
from msdesign.store.locations import DataRoot
from msdesign.store.results import Protection, protect, record_result, register_replica


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coordination")
    owner = tmp_path/"study"
    initialize(owner)
    for path in ("calibration", "wave", "events"):
        (owner/path).write_bytes(path.encode())
    raw, events = record_result(owner, "acquisition",
                                [("raw", None, ["wave", "calibration"]), ("events", None, ["events", "calibration"])],
                                basis="acquisition/v1", sources=())
    protect(owner, Protection(raw, "lab", "process", "run-1", policy="raw"))
    protect(owner, Protection(events, "lab", "process", "run-1"))
    return owner, DataRoot.create(tmp_path/"backup"), {"raw": raw, "events": events}


def _selection(root, items):
    return select(items, {"read": Use(("events",)), "reduce": Use(("raw",), ("gain/v1",), ("reader/v1",))},
                  roots={batch_id(root): root}, selected=["raw"])


def _sample(selection, folder):
    folder.mkdir(parents=True)
    for name, f in selection.files.items():
        (folder/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f.path, folder/name)
    manifest = selection.describe()
    assert len(manifest) == selection.description_bytes
    (folder/"archive.json").write_bytes(manifest)
    return folder


def _once(plan):
    return {plan.key: m.Approval("operator", (plan.key,), operation=plan.id)}.get


def test_selection_uses_explicit_content_and_local_owners_only(fixture, tmp_path):
    root, target, items = fixture
    roots = {batch_id(root): root}
    raw = select(items, {"inspect": Use(("raw",))}, roots=roots, absent={"raw": ["optional"]})
    assert len(raw.reviews[0].records) == 2 and set(raw.items) == {"raw"}
    assert raw.payload_bytes == 15 and len(raw.files) == 2
    sample = _sample(raw, tmp_path/"partial")
    (sample/next(iter(raw.files))).with_name("optional").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="absence"):
        check_archive(sample)
    selection = _selection(root, items)
    assert selection.selected == ("raw",) and selection.payload_bytes == 21 and len(selection.files) == 3
    plan = m.preview_archive(root, selection, target, scratch={root: 10})
    assert len(plan.changes) == 4 and plan.volumes[0]["peak"] == 31 + selection.description_bytes
    assert not plan.blockers and not (target.path/"archives").exists()
    assert operation_status(root, plan.id) is None
    with read_index(root) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='maintenance'").fetchone()
    another = tmp_path/"second"
    another.mkdir()
    (another/"events").write_bytes(b"events")
    derived, = record_result(another, "acquisition", [("events", None, ["events"])],
                             basis="reduction/v2", sources=[items["raw"]])
    roots[batch_id(another)] = another
    evidence = dict(items, later=derived, settings=Inline("setup@1", "setup/v1", {"gain": [2]}))
    one = select(evidence, {"compare": Use(("events", "later", "settings"))}, roots=roots,
                 members={"events": [root/"events"]})
    assert len(one.files) == 2 and one.items["later"]["sources"] == (items["raw"],)
    assert one.items["events"]["partial"] and "raw" not in one.items and one.refresh() == one
    with pytest.raises(ValueError):
        select(items, {"read": Use(("raw",))}, roots=roots, members={"raw": [root/"events"]})
    with pytest.raises(ValueError):
        select(items, {"read": Use(("raw",))}, roots=roots, absent={"raw": ["wave"]})
    with pytest.raises(ValueError):
        select(items, {"bad": Use(("unknown",))}, roots=roots)
    compact = select({"settings": evidence["settings"]}, {"edit": Use(("settings",))})
    evidence["settings"].value["gain"].append(3)
    assert inspect_archive(_sample(compact, tmp_path/"small")).items["settings"]["value"]["gain"] == (2,)


def test_archive_detached_partial_independent_and_bound_to_its_version(fixture, tmp_path, monkeypatch):
    root, target, items = fixture
    selection = _selection(root, items)
    sample = _sample(selection, target.path/"one")
    assert str(root).encode() not in (sample/"archive.json").read_bytes()
    version = inspect_archive(sample).version
    root.rename(tmp_path/"offline")
    copy = shutil.copytree(sample, tmp_path/"other")
    assert inspect_archive(copy, expected=version).folder == copy
    assert not (copy/"index.sqlite").exists()
    (copy/next(n for n in selection.files if n.endswith("/wave"))).unlink()
    assert check_archive(copy, "reduce").content == "missing"
    assert check_archive(copy, "read").content == "unverified"
    independent = target.new_study("recovery")
    with pytest.raises(FileExistsError):
        target.new_study("recovery")
    plan = m.preview_restore(independent, copy, target, purpose="read", expected=version)
    receipt = plan.review.archive.provenance("read")
    assert set(json.loads(receipt)["items"]) == {"events"}
    assert not plan.blockers and plan.scope["bytes"] == 17 + len(receipt)
    assert m.preview_restore(independent, copy, target, purpose="reduce").blockers
    assert list((target.path/"studies").iterdir()) == [independent]
    assert not any(path.exists() for path in plan.changes)
    proof = Evidence(version, "read", "science", "confirmed", "analysis-3")
    report = check_archive(copy, "read", deep=True, evidence=[proof])
    assert report.content == "verified" and report.verified_bytes == 17 and report.evidence == (proof,)
    assert report.support["independence"] == "self-contained" and report.support["science"] == "confirmed"
    assert report.support["native"] == report.support["source"] == report.support["recovery"] == "unchecked"
    assert check_archive(copy, "reduce").support["independence"] == "external"
    assert check_archive(copy, "reduce").requirements["external"] == ("gain/v1",)
    with pytest.raises(ValueError):
        check_archive(copy, "reduce", evidence=[proof])
    with monkeypatch.context() as mp:
        mp.setattr("msdesign.store.archives.fingerprint", lambda _: pytest.fail("unexpected hash"))
        assert check_archive(copy, "read", deep=True, previous=report).content == "verified"
        assert check_archive(sample, "read", previous=report).content == "unverified"
    (copy/next(n for n in selection.files if n.endswith("/events"))).write_bytes(b"edited")
    assert check_archive(copy, "read", deep=True, previous=report).content == "conflict"
    doc = copy/"archive.json"
    data = json.loads(doc.read_bytes())
    doc.write_text(json.dumps(dict(data, title="changed")))
    with pytest.raises(ValueError, match="version"):
        inspect_archive(copy, expected=version)
    doc.write_text(json.dumps(dict(data, format="msdesign.archive/2")))
    with pytest.raises(ValueError, match="Unsupported"):
        inspect_archive(copy)
    doc.write_text('{"id":1,"id":2}')
    with pytest.raises(ValueError, match="Repeated"):
        inspect_archive(copy)
    for invalid in ("data/../unsafe", "C:/external", "data/aux", "data/x:stream", "data/a\\b"):
        doc.write_text(json.dumps(dict(data, files={invalid: {}})))
        with pytest.raises(ValueError):
            inspect_archive(copy)


def test_grouped_members_preserve_shared_support_and_reject_linked_data(fixture):
    root, target, _ = fixture
    left, right = record_result(root, "channels", [
        ("trace", "a", ["wave", "calibration"]), ("trace", "b", ["events", "calibration"])],
        basis="channels/v1", sources=())
    roots = {batch_id(root): root}
    part = select({"b": right}, {"read": Use(("b",))}, roots=roots)
    assert len(part.files) == 2 and part.items["b"]["origin"] == right
    pair = select({"pair": left._replace(member=None)}, {"read": Use(("pair",))}, roots=roots)
    folder = _sample(pair, target.path/"pair")
    members = inspect_archive(folder).items["pair"]["members"]
    assert len(pair.files) == 3 and members["a"][1] == members["b"][1]
    (target.path/"alias").hardlink_to(folder/members["a"][1])
    assert check_archive(folder, "read").content == "conflict"


def test_bounded_decisions_recheck_every_step_and_replay_receipt_only(fixture, tmp_path):
    root, target, items = fixture
    folder = _sample(_selection(root, items), target.path/"one")
    plan = m.preview_verify(root, folder)
    assert m.preview_verify(root, folder).key == plan.key
    with pytest.raises(PermissionError):
        m.verify_archive(plan, lambda _: True)
    expired = m.Approval("old", (plan.key,), expires=time()-1)
    with pytest.raises(PermissionError):
        m.verify_archive(plan, lambda _: expired)
    scoped = replace(expired, task="analysis", expires=None)
    with pytest.raises(PermissionError):
        m.verify_archive(plan, lambda _: scoped, task="other")
    assert not operation_status(root, plan.id)
    checked = []
    receipt = m.verify_archive(plan, lambda _: scoped, task="analysis", progress=checked.append)
    assert receipt["state"] == "completed" and receipt["result"]["verified_bytes"] == 21
    assert len(checked) == 3 and not receipt["result"]["exceptions"]
    assert m.verify_archive(plan, lambda _: pytest.fail("must not restart"), progress=checked.append) == receipt
    different = m.preview_verify(root, folder, purpose="read")
    with pytest.raises(ValueError, match="reused"):
        m.verify_archive(replace(different, id=plan.id), _once(different))
    with pytest.raises(PermissionError):
        m.verify_archive(different, _once(plan))
    assert m.verify_archive(different, _once(different))["result"]["verified_bytes"] == 17
    with read_index(root) as db:
        assert db.execute("SELECT COUNT(*) FROM maintenance").fetchone()[0] == 2
    another = m.preview_verify(root, folder)
    policy = {another.key: replace(expired, expires=time()+30)}
    with pytest.raises(PermissionError):
        m.verify_archive(another, policy.get, progress=lambda _: policy.clear())
    stopped = operation_status(root, another.id)
    assert stopped["state"] == "failed" and len(stopped["result"]["checked_before_stop"]) == 1
    assert m.verify_archive(another, _once(another))["state"] == "failed"
    current = replace(expired, expires=time()+30)
    changed = m.preview_verify(root, folder)
    different_grants = iter((current, replace(current, basis="another")))
    with pytest.raises(PermissionError, match="Changed"):
        m.verify_archive(changed, lambda _: next(different_grants))
    assert m.verify_archive(m.preview_verify(root, folder), lambda _: current)["state"] == "completed"


def test_recheck_before_admission_and_shared_risk(fixture, tmp_path):
    root, target, items = fixture
    selection = _selection(root, items)
    plan = m.preview_archive(root, selection, target)
    limited = m.Approval("small", (plan.key,), expires=time()+30, limit=plan.scope["bytes"]-1)
    with pytest.raises(PermissionError), m._operation(plan, lambda _: limited):
        pytest.fail()
    protect(root, Protection(items["raw"], "peer", "replay", "task", "use"))
    with pytest.raises(ValueError, match="changed"), m._operation(plan, _once(plan)):
        pytest.fail()
    review = m.preview_release(root, [items["raw"]], [root/"wave"])
    assert "pinned original" in review.blockers and "no remaining verified set" in review.blockers
    with pytest.raises(ValueError, match="Blocked"), m._operation(review, _once(review)):
        pytest.fail()
    raw = items["raw"]
    for name in ("wave", "calibration"):
        p = target.path/raw.batch/name
        p.parent.mkdir(exist_ok=True)
        shutil.copyfile(root/name, p)
    register_replica(root, raw, target)
    both = m.preview_release(root, [raw], [root/"wave", target.path/raw.batch/"wave"])
    assert both.review.impacts[0].before.independent == 1 and both.blockers
    path = target.path/raw.batch/"wave"
    quarantine = m.preview_release(root, [raw], [path], action="quarantine", destination=target)
    assert quarantine.scope["bytes"] == 0 and quarantine.scope["affected_bytes"] == 4
    assert quarantine.changes == (path, target.path/"quarantine"/quarantine.id/raw.batch/"wave")
    assert m.preview_release(root, [raw], [path], action="purge").blockers
    assert not (target.path/"quarantine").exists()
    p = m.preview_archive(root, _selection(root, items), target)
    wave = root/"wave"
    wave.rename(root/"former")
    wave.write_bytes(b"wave")
    with pytest.raises(ValueError, match="Unverified"), m._operation(p, _once(p)):
        pytest.fail()
    assert not operation_status(root, p.id)


def test_competing_exits_recheck_the_last_copy_and_do_not_authorize_other_roles(fixture):
    root, target, _ = fixture
    path = root/"field"
    path.write_bytes(b"field")
    result, = record_result(root, "basis", [("response", "unit", [path])], basis="field/v1", sources=())
    second = target.path/result.batch/path.name
    second.parent.mkdir()
    shutil.copyfile(path, second)
    register_replica(root, result, target)
    protect(root, Protection(result, "work", "reuse", "v1", policy="cache"))
    left = m.preview_release(root, [result], [path])
    right = m.preview_release(root, [result], [second])
    assert not left.blockers and not right.blockers
    policy = m.Approval("cache only", (left.key, right.key), expires=time()+20, limit=5)
    with pytest.raises(OSError, match="before recording"), m._operation(left, lambda _: policy) as (op, _):
        with pytest.raises(RuntimeError, match="already owned"), m._operation(right, _once(right)):
            pytest.fail()
        op.before_step()
        path.rename(root/"isolated")
        raise OSError("Interrupted before recording the move")
    assert not path.exists() and not operation_status(root, left.id)["result"]
    m.reconcile(root, left.id, stopped_by="isolated fixture inspected, no writer")
    with pytest.raises(ValueError, match="changed"), m._operation(right, _once(right)):
        pytest.fail()
    assert "no remaining verified set" in m.preview_release(root, [result], [second]).blockers
    (root/"isolated").rename(path)
    protect(root, Protection(result, "publication", "review", "source", "original"))
    right = m.preview_release(root, [result], [second])
    assert not right.blockers
    with pytest.raises(PermissionError, match="policy"), m._operation(right, lambda _: replace(policy, scopes=(right.key,))):
        pytest.fail()


def test_changed_after_read_preserves_the_last_proof_and_stops(fixture):
    root, target, items = fixture
    folder = _sample(_selection(root, items), target.path/"check")
    plan = m.preview_verify(root, folder)
    seen = []

    def progress(member):
        if not seen:
            (folder/member.path).write_bytes(b"new")
        seen.append(member.path)

    with pytest.raises(ValueError, match="during verification"):
        m.verify_archive(plan, _once(plan), progress=progress)
    state = operation_status(root, plan.id)
    assert state["state"] == "unknown" and state["result"]["checked_before_stop"] == tuple(seen)
    assert check_archive(folder, deep=True).content == "conflict"
    m.reconcile(root, plan.id, stopped_by="test callback returned")
    assert m.preview_verify(root, folder).blockers


@pytest.mark.parametrize("stop", ["copy", "verify", "publish", "register"])
def test_interrupted_handoff_preserves_proven_effects_without_retry(fixture, tmp_path, stop):
    root, target, items = fixture
    plan = m.preview_archive(root, _selection(root, items), target, migrate=True)
    rival = m.preview_archive(root, plan.review, target)
    phases = ("copy", "verify", "publish", "register")
    folder = plan.changes[0].parent
    with pytest.raises(OSError, match="interrupted"):
        with m._operation(plan, _once(plan)) as (op, _):
            assert operation_status(root, plan.id)["state"] == "running"
            with pytest.raises(RuntimeError, match="already owned"), m._operation(rival, _once(rival)):
                pytest.fail()
            for phase in phases:
                op.before_step()
                if phase == stop:
                    raise OSError("interrupted")
                if phase == "publish":
                    op.confirm(publish=inspect_archive(_sample(plan.review, folder)).version)
                else:
                    op.confirm(**{phase: f"fixture/{phase}"})
    interrupted = operation_status(root, plan.id)
    assert interrupted["state"] == "unknown" and set(interrupted["result"]) == set(phases[:phases.index(stop)])
    with m._operation(plan, _once(plan)) as (op, previous):
        assert op is None and previous == interrupted
    with pytest.raises(RuntimeError, match="Reconcile"), m._operation(rival, _once(rival)):
        pytest.fail()
    with pytest.raises(ValueError):
        m.reconcile(root, rival.id, stopped_by="wrong")
    closed = m.reconcile(root, plan.id, stopped_by="fixture writer stopped")
    assert closed["state"] == "failed" and closed["result"]["stopped_by"]
    if stop == "register":
        assert check_archive(folder, expected=closed["result"]["publish"], deep=True).content == "verified"
        assert "register" not in closed["result"]
    else:
        assert not any(p.exists() for p in plan.changes)
    assert (root/"wave").read_bytes() == b"wave"
