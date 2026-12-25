"""Research archive contracts. All writes use isolated, disposable evidence."""
from dataclasses import replace
import json
import shutil
from time import time

import pytest

from msdesign.execution import maintenance as m, ownership
from msdesign.store.archives import (Inline, RestoreSource, Use, admit_restore, check_archive, inspect_archive,
                                     select, switch_binding)
from msdesign.store.assets import Inputs
from msdesign.store.index import batch_id, initialize, operation_status, read_index
from msdesign.store.locations import DataRoot
from msdesign.store.results import (Protection, bind_published, bindings, end_protection, protect, record_result,
                                    register_replica)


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
    (root/"optional").write_bytes(b"new sidecar")
    with pytest.raises(ValueError, match="absence"):
        raw.refresh()
    selection = _selection(root, items)
    assert selection.selected == ("raw",) and selection.payload_bytes == 21 and len(selection.files) == 3
    plan = m.preview_archive(root, selection, target, scratch={root: 10})
    assert len(plan.changes) == 4 and plan.scope["content_bytes"] == 21 + selection.description_bytes
    assert plan.volumes[0]["peak"] == plan.scope["bytes"] > plan.scope["storage_bytes"] + 10
    assert plan.scope["storage_bytes"] >= plan.scope["content_bytes"]
    assert not plan.blockers and not (target.path/"archives").exists()
    low = m.Space(keep_free={target.path: plan.volumes[0]["free"]})
    with pytest.raises(ValueError, match="Insufficient headroom"):
        m.create_archive(plan, _once(plan), space=low)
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
    partial = m.preview_archive(root, one, target)
    m.create_archive(partial, _once(partial))
    review = m.preview_release(root, [items["events"]], [root/"events"]).review
    assert any(not i.after.online for i in review.impacts if items["events"] in i.results)
    assert {f.status for _, r in review.replicas for f in r.files} == {"verified", "unrecorded"}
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
    assert set(plan.review.items) == {"events"}
    assert not plan.blockers and plan.scope["content_bytes"] == 17 + plan.review.description_bytes
    limited = m.preview_restore(independent, copy, target, purpose="read", scratch={tmp_path: 1024},
                                space=m.Space(budget=plan.scope["bytes"]))
    assert limited.blockers and limited.volumes[0]["budget_shortfall"] == 1024
    assert m.preview_restore(independent, copy, target, purpose="reduce").blockers
    assert list((target.path/"studies").iterdir()) == [independent]
    assert not any(path.exists() for path in plan.changes)
    first = check_archive(copy, "read", deep=True)
    proof = first.attest("science", "confirmed", "analysis-3")
    report = check_archive(copy, "read", previous=first, evidence=[proof])
    assert report.content == "verified" and report.verified_bytes == 17 and report.evidence == (proof,)
    assert report.support["independence"] == "self-contained" and report.support["science"] == "confirmed"
    assert report.support["native"] == report.support["source"] == report.support["recovery"] == "unchecked"
    assert check_archive(copy, "reduce").support["independence"] == "external"
    assert check_archive(copy, "reduce").requirements["external"] == ("gain/v1",)
    with pytest.raises(ValueError):
        check_archive(copy, "reduce", evidence=[proof])
    with pytest.raises(ValueError):
        check_archive(copy, "read", previous=first, evidence=[proof], contexts={"science": "new source"})
    completed = m.restore(plan, _once(plan))
    assert completed["result"]["anchored"] == ("",)
    copied_owner = tmp_path/"copied-owner"
    copied_owner.mkdir()
    shutil.copyfile(independent/"index.sqlite", copied_owner/"index.sqlite")
    with pytest.raises(ValueError, match="owner"):
        m.open_restore(copied_owner, plan.id)
    copy.rename(tmp_path/"detached")
    restored = m.open_restore(independent, plan.id)
    assert restored.verified_bytes == 17 and restored.archive.origins[""] == version
    assert not (restored.archive.folder/"index.sqlite").exists()
    ref, = admit_restore(restored)
    assert ref.batch != items["events"].batch and ref.member == "read"
    consumer = target.new_study("consumer")
    initialize(consumer)
    with monkeypatch.context() as mp:
        mp.setattr("msdesign.store.assets.fingerprint", lambda _: pytest.fail("unexpected hash"))
        bound = bind_published(consumer, restored.archive.folder, ref, kind="record")
        source = bound/"source.json"
        assert Inputs(consumer).identify(source).startswith("record:")
        assert check_archive(bound, deep=True, previous=restored).verified_bytes == 17
    claim = Protection(ref, batch_id(consumer), "reuse", "record", "binding")
    assert end_protection(bound, claim, stopped=True, consumer=consumer)
    (tmp_path/"detached").rename(copy)
    (bound/restored.members[0].path).write_bytes(b"edited")
    assert m.open_restore(independent, plan.id, "read").content != "verified"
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
    doc.write_text(json.dumps(dict(data, format="msdesign.archive/99")))
    with pytest.raises(ValueError, match="Unsupported"):
        inspect_archive(copy)
    doc.write_text('{"id":1,"id":2}')
    with pytest.raises(ValueError, match="Repeated"):
        inspect_archive(copy)
    for invalid in ("data/../unsafe", "C:/external", "data/aux", "data/x:stream", "data/a\\b"):
        doc.write_text(json.dumps(dict(data, files={invalid: {}})))
        with pytest.raises(ValueError):
            inspect_archive(copy)


@pytest.mark.parametrize("stop", ["copying", "copied", "published"])
def test_join_independent_studies_and_switch_only_accepted_use(fixture, tmp_path, stop):
    root, target, items = fixture
    archive = _sample(_selection(root, items), target.path/"first")
    point = select({"point": Inline("scan/1", "scan", {"id": 2**53+1})}, {"read": Use(("point",))})
    other = _sample(point, target.path/"second")
    users = [tmp_path/name for name in ("analysis", "baseline")]
    for path in users:
        initialize(path)
        bind_published(path, root, items["events"], kind="record", purpose="beam/read")
    consumer, baseline = users
    claim, = bindings(consumer)
    original = bindings(baseline)
    sources = {"beam": RestoreSource(archive, ("read", "reduce"), inspect_archive(archive).version),
               "scan": RestoreSource(other, (), selected=("point",))}
    plan = m.preview_restore(root, sources, target)
    assert len(plan.review.files) == 3

    def interrupt(event):
        if event["phase"] == stop:
            raise OSError("stopped")

    with pytest.raises(OSError, match="stopped"):
        m.restore(plan, _once(plan), progress=interrupt)
    assert m.restore(plan, _once(plan))["state"] == "unknown"
    m.reconcile(root, plan.id, stopped_by="stopped writer")
    if stop == "published":
        archive.rename(tmp_path/"unmounted")
    resume = m.preview_resume(root, plan.id)
    done = m.resume_archive(resume, _once(resume))
    assert done["result"]["anchored"] == ("beam",)
    full = m.open_restore(root, resume.id)
    assert full.archive.items["scan/point"]["value"]["id"] == 2**53+1
    refs = admit_restore(full)
    report = m.open_restore(root, resume.id, "beam/read")
    with pytest.raises(ValueError, match="Insufficient"):
        switch_binding(consumer, root, claim, report, stopped=True)
    proof = [report.attest(k, "not_applicable" if k == "native" else "confirmed", "independent event read")
             for k in ("source", "science", "recovery", "native")]
    ready = replace(report, evidence=proof)
    with pytest.raises(ValueError, match="stopped"):
        switch_binding(consumer, root, claim, ready, stopped=False)
    with pytest.raises(ValueError, match="stopped"):
        switch_binding(consumer, baseline, claim, ready, stopped=True)
    assert bindings(consumer) == (claim,)
    assert switch_binding(consumer, root, claim, ready, stopped=True) in refs
    assert bindings(baseline) == original and bindings(consumer, retired=True) == (claim,)
    assert bindings(consumer)[0].result.member == "beam/read"
    with pytest.raises(ValueError, match="Retired"):
        Inputs(consumer).identify(root/"events")
    assert Inputs(baseline).identify(root/"events")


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
    choices = (("pair", "b"),)
    with pytest.raises(ValueError, match="narrow"):
        m.preview_restore(root, folder, target, purpose="read", selected=choices)
    plan = m.preview_restore(root, folder, target, selected=choices)
    assert not m.restore(plan, _once(plan))["result"]["anchored"]
    restored = m.open_restore(root, plan.id, "selected")
    assert restored.archive.items["pair"]["partial"] and set(restored.archive.files) == set(members["b"])
    assert restored.support["source"] == "unchecked"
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


@pytest.mark.parametrize("stop", ["copying", "copied", "verified", "prepared", "published", "registered"])
def test_interrupted_handoff_preserves_proven_effects_without_retry(fixture, monkeypatch, stop):
    root, target, items = fixture
    choice = _selection(root, items)
    plan = m.preview_archive(root, choice, target, migrate=True)
    folder = plan.changes[0].parent
    seen = []

    def interrupt(event):
        seen.append(event)
        if event["phase"] == stop:
            with pytest.raises(RuntimeError, match="already owned"):
                m.create_archive(m.preview_archive(
                    root, choice, DataRoot.create(root.parent/"other")), _once(plan))
            raise OSError("interrupted")

    with pytest.raises(OSError, match="interrupted"):
        m.create_archive(plan, _once(plan), progress=interrupt)
    interrupted = operation_status(root, plan.id)
    assert interrupted["state"] == "unknown" and not m.Space.progress()
    assert m.create_archive(plan, lambda _: pytest.fail("automatic replay")) == interrupted
    with pytest.raises(ValueError):
        m.preview_resume(root, plan.id)
    m.reconcile(root, plan.id, stopped_by="test writer has exited")
    again = m.preview_resume(root, plan.id)
    published = stop in ("published", "registered")
    assert folder.exists() == published
    assert (again.action == "register") == published
    assert set(again.scope["copy"]) <= set(again.scope["verify"])
    if stop == "copied":
        assert seen[-1]["member"] not in again.scope["copy"] and seen[-1]["member"] in again.scope["verify"]
    with pytest.raises(PermissionError):
        m.resume_archive(again, _once(plan))
    resumed = []
    if stop in ("prepared", "published", "registered"):
        assert not again.scope["storage_bytes"] and again.scope["bytes"] > 0
        monkeypatch.setattr(m, "copy_member", lambda *a: pytest.fail("repeat copy"))
        monkeypatch.setattr(m, "verify_member", lambda *a: pytest.fail("repeat check"))
    done = m.resume_archive(again, _once(again), progress=resumed.append)
    assert done["state"] == "completed" and done["result"]["registered"] == (batch_id(root),)
    assert m.resume_archive(again, lambda _: None) == done
    assert check_archive(folder, expected=done["result"]["published"], deep=True).content == "verified"
    if stop in ("copied", "verified"):
        assert all(e["phase"] != "copied" or e["member"] != seen[-1]["member"] for e in resumed)
    assert (root/"wave").read_bytes() == b"wave"
    with pytest.raises(ValueError):
        m.preview_resume(root, plan.id)


def test_use_bindings_preserve_shared_payload_and_distinct_archives(fixture):
    root, target, items = fixture
    roles = {"left/source": root/"wave", "right/source": root/"wave"}
    uses = {"read": Use(("raw",), bindings=roles), "edit": Use(("events",), unresolved=("model inputs",))}
    roots = {batch_id(root): root}
    with pytest.raises(ValueError, match="Unbound"):
        select(items, {"read": Use(("events",), bindings=roles)}, roots=roots)
    for _ in range(2):
        choice = select(items, uses, roots=roots)
        plan = m.preview_archive(root, choice, target)
        result = m.create_archive(plan, _once(plan))
        folder = plan.changes[0].parent
        model = inspect_archive(folder, expected=result["result"]["published"])
        assert len(set(model.bindings("read").values())) == 1 and len(model.files) == 3
        assert check_archive(folder, "edit", deep=True).support["independence"] == "unknown"
        assert str(root).encode() not in (folder/"archive.json").read_bytes()
    projected = m.preview_release(root, [items["raw"]], [root/"wave"])
    assert len(projected.review.replicas) == 4
    assert {location.purposes for location, _ in projected.review.replicas} == {("read",), ("edit",)}
    assert len(projected.review.impacts[0].after.online) == 2
    assert projected.review.impacts[0].after.independent == 1
    assert "insufficient independent sets" in projected.blockers
    member = model.bindings("read")["left/source"]
    assert "Cannot remove individual archive members" in m.preview_release(root, [items["raw"]], [member]).blockers
    (folder/"extra").write_bytes(b"undeclared")
    with pytest.raises(ValueError, match="Unexpected"):
        check_archive(folder, deep=True)


def test_publish_rechecks_digest_scope_and_racing_target(fixture):
    root, target, items = fixture
    for fault in ("digest", "protect", "extra", "race", "replace"):
        choice = select(items, {"read": Use(("raw",))}, roots={batch_id(root): root},
                        expected={root/"wave": "0"*64} if fault == "digest" else None)
        plan = m.preview_archive(root, choice, target)
        final = plan.changes[0].parent

        def inject(event):
            if event["phase"] == "prepared":
                if fault == "protect":
                    protect(root, Protection(items["raw"], "other", "review", "v1", "lock"))
                if fault == "race":
                    final.mkdir(parents=True)
                if fault == "extra":
                    (target.path/".staging"/plan.id/"unexpected").write_bytes(b"outside")
                if fault == "replace":
                    name, original = next(iter(choice.files.items()))
                    path = target.path/".staging"/plan.id/name
                    path.rename(target.path/"original-copy")
                    path.write_bytes(b"x"*original.stamp[2])

        with pytest.raises((FileExistsError, ValueError, PermissionError)):
            m.create_archive(plan, _once(plan), progress=inject)
        m.reconcile(root, plan.id, stopped_by="isolated injection completed")
        assert not final.exists() or fault == "race" and not list(final.iterdir())
    assert not m.Space.progress()


def test_verification_interrupted_inside_member_does_not_certify_or_copy_again(fixture, monkeypatch):
    root, target, items = fixture
    plan = m.preview_archive(root, _selection(root, items), target)
    member = next(iter(plan.review.files))

    def partial_read(path):
        with path.open("rb") as stream:
            assert stream.read(1)
        raise OSError("interrupted verification")

    with monkeypatch.context() as mp, pytest.raises(OSError, match="verification"):
        mp.setattr("msdesign.store.archives.fingerprint", partial_read)
        m.create_archive(plan, _once(plan))
    m.reconcile(root, plan.id, stopped_by="interrupted test read has closed")
    again = m.preview_resume(root, plan.id)
    assert member not in again.scope["copy"] and member in again.scope["verify"]
    path = target.path/".staging"/plan.id/member
    path.write_bytes(b"x"*path.stat().st_size)
    with pytest.raises(ValueError, match="mismatch"):
        m.resume_archive(again, _once(again))
    assert not plan.changes[0].parent.exists()
    m.reconcile(root, again.id, stopped_by="rejected changed copy")


def test_cross_batch_resume_after_rename_and_after_partial_registration(fixture, monkeypatch):
    root, target, items = fixture
    second = target.new_study("other")
    (second/"data").write_bytes(b"result")
    ref, = record_result(second, "obs", [("read", None, ["data"])], basis="v1", sources=[items["raw"]])
    roots = {batch_id(root): root, ref.batch: second}
    choice = select(dict(items, obs=ref), {"use": Use(("raw", "obs"))}, roots=roots)
    plan = m.preview_archive(root, choice, target)
    publish = m.publish_archive

    def lost_ack(*args):
        publish(*args)
        raise OSError("after rename")

    with monkeypatch.context() as mp:
        mp.setattr(m, "publish_archive", lost_ack)
        with pytest.raises(OSError, match="after rename"):
            m.create_archive(plan, _once(plan))
    m.reconcile(root, plan.id, stopped_by="no live writer")
    resume = m.preview_resume(root, plan.id)
    assert resume.action == "register" and len(resume.changes) == 2

    def stop(event):
        if event["phase"] == "registered":
            raise OSError("registration interrupted")

    with pytest.raises(OSError, match="registration"):
        m.resume_archive(resume, _once(resume), progress=stop)
    m.reconcile(root, resume.id, stopped_by="no live writer")
    last = m.preview_resume(root, resume.id)
    assert len(last.changes) == 1 and len(last.scope["remaining"]) == 1
    result = m.resume_archive(last, _once(last))
    assert result["result"]["registered"] == tuple(sorted(roots))
    for item, n in ((items["raw"], "wave"), (ref, "data")):
        assert len(m.preview_release(roots[item.batch], [item], [roots[item.batch]/n]).review.replicas) == 1
