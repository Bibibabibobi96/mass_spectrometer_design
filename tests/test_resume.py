"""Inject faults using plain Python subprocesses outside real batches."""
from dataclasses import replace
from functools import partial
import sqlite3
import sys
import pytest
from msdesign.assemblies.models.return_detection import detector_focus
from msdesign.compute.dual_stripe_mr_tof import operating_point, read_point
from msdesign.execution import Run
from msdesign.execution.runner import _admit, native_cost
from msdesign.invocations.operation import Evidence, Files, Growth, Operation
from msdesign.store.assets import asset
from msdesign.store.index import attempt, batch_id, encode, read_index, reserve, transaction


def test_old_index_stays_readable_without_resetting_candidate_history(tmp_path):
    from contextlib import closing
    with closing(sqlite3.connect(tmp_path/"index.sqlite")) as db, db:
        db.execute("CREATE TABLE attempts(id,kind,status,charged_kind,starts,charge,process_s)")
        db.execute("INSERT INTO attempts VALUES('old','fly','published','fly',1,1,2.5)")
    costs = native_cost(tmp_path, ["old"])
    assert costs.fly_starts == 1 and costs.process_s == 2.5 and costs.publish_s is None
    with pytest.raises(ValueError, match="(?i)Historical batch"):
        Run(tmp_path)
    with read_index(tmp_path) as db:
        assert db.execute("SELECT id FROM attempts").fetchone()[0] == "old"
        assert not db.execute("SELECT name FROM sqlite_master WHERE name='candidates'").fetchall()


def test_archived_evidence_needs_an_external_snapshot_and_matching_content(tmp_path):
    from contextlib import closing
    from msdesign.store.legacy import open_archive
    from msdesign.store.assets import fingerprint
    root = tmp_path / "originals"
    root.mkdir()
    snapshot = tmp_path / "catalog.sqlite"
    with pytest.raises(FileNotFoundError), open_archive(root, snapshot):
        pass
    assert not snapshot.exists()
    source = root / "summary.json"
    source.write_bytes(b"[1]")
    record = dict(bytes=3, sha256=fingerprint(source))
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("CREATE TABLE runs(id, path, records)")
        db.execute("INSERT INTO runs VALUES ('r1', '.', ?)", (encode({source.name: record}),))
    with pytest.raises(ValueError, match="outside"), open_archive(root, source):
        pass
    with open_archive(root, snapshot) as archive:
        assert archive.receipt("r1", source.name) == [1]
        with pytest.raises(ValueError, match="Outside"):
            archive.read(dict(record, path=str(snapshot)))
        source.write_bytes(b"[2]")
        with pytest.raises(ValueError, match="changed"):
            archive.receipt("r1", source.name)


def test_window_and_rejection(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        read_point(tmp_path, "missing")
    assert not (tmp_path / "index.sqlite").exists()
    run = Run(tmp_path)
    calls = []
    def measure(stage, inputs, parent, previous_work):
        calls.append(stage)
        return dict(valid=True,accepted=True,qualified=None)
    with pytest.raises(ValueError):
        operating_point({"s":1},root=run.root,start_from="second_prism",measure=measure)
    assert not calls
    def mutate(stage, inputs, parent, previous_work):
        inputs["grid"]["pitch"][0] = 8.
    config = {"grid": {"pitch": [1.]}}
    with pytest.raises(TypeError):
        operating_point(config, root=run.root, measure=mutate, stop_after="oa_focus")
    result = dict(valid=True, accepted=True, fit={"volts": [20.]})
    point = operating_point(config, root=run.root, measure=lambda *_: result, stop_after="oa_focus")
    config["grid"]["pitch"][0] = 3.
    result["fit"]["volts"].clear()
    assert point == read_point(tmp_path, point.ref)
    assert point.inputs["grid"]["pitch"] == (1.,) and point.result["fit"]["volts"] == (20.,)
    with pytest.raises(TypeError):
        point.result["fit"]["volts"] = (0.,)
    p1 = operating_point({"s":1},root=run.root,measure=measure,stop_after="first_prism")
    assert len(calls)==4
    with pytest.raises(ValueError):
        operating_point({"s":.6},root=run.root,resume=p1.ref,measure=measure)
    with pytest.raises(ValueError):
        operating_point(root=run.root,resume=p1.ref,measure=lambda *_:dict(valid=False,accepted=False))
    with transaction(tmp_path):
        # A concurrent writer reservation must not prevent this read.
        assert read_point(tmp_path,p1.ref)==p1
    window = dict(resume=p1.ref,start_from="second_prism",stop_after="second_prism")
    p2 = operating_point(root=run.root,measure=measure,**window)
    assert p2.parent==p1.ref and len(calls)==5
    assert operating_point(root=tmp_path,**window)==p2
    with transaction(tmp_path) as db:
        db.execute("UPDATE points SET result='{}' WHERE ref=?",(p1.ref,))
    with pytest.raises(ValueError):
        read_point(tmp_path,p2.ref)


def test_direct_dependencies_reuse_prefix_and_resolve_only_requested_stages(tmp_path):
    run = Run(tmp_path)
    resolved, measured = [], []

    def stage_inputs(stage, config):
        resolved.append(stage)
        return {"voltage": config[stage]}

    def measure(stage, inputs, parent, previous_work):
        measured.append(stage)
        return dict(valid=True,accepted=True)

    options = dict(root=run.root,stage_inputs=stage_inputs,measure=measure)
    oa = operating_point({"oa_focus": 10},stop_after="oa_focus",**options)
    assert resolved == measured == ["oa_focus"]
    first = operating_point({"oa_focus": 10,"mirror": 20},stop_after="mirror",**options)
    second = operating_point({"oa_focus": 10,"mirror": 30},resume=oa.ref,stop_after="mirror",**options)
    assert first.parent == second.parent == oa.ref
    assert first.ref != second.ref
    assert measured == ["oa_focus","mirror","mirror"]
    with pytest.raises(ValueError,match=oa.ref):
        operating_point({"oa_focus": 11,"mirror": 30},resume=oa.ref,stop_after="mirror",**options)


def test_detector_extracts_from_stripe_tracks_without_native_action(tmp_path, monkeypatch):
    from dataclasses import asdict, replace
    from types import SimpleNamespace
    import numpy as np
    from research.compact_mr import archive, run as mr
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion
    from msdesign.store.codecs.observations import read_observations

    source = ParticleRelease(ion(524,1),[11,22,33],[1,1,1],[0,0,0],
                             [[0,0,z] for z in (.9,1,1.1)],[[0,0,-1]]*3)
    from msdesign.tracing.motion import MotionOrigin, SampledTrack
    from msdesign.tracing.terminal import StopReason, TrackEnd

    origin = MotionOrigin(source, "stripe")
    tracks = mr.simion.FlightTracks(tmp_path/"stripe", source, tuple(
        SampledTrack([0., 2.], [position, [0., 0., -.1]], source.velocity_m_s[:2],
                     TrackEnd(pid, StopReason.CONTACT, complete=True, stop_s=2.), origin=origin)
        for pid, position in zip(source.particle_id, source.position_m, strict=True)))
    stripe = SimpleNamespace(result={"attempt":"stripe","field":"published.pa","target_k":1.})
    (tmp_path/"stripe").mkdir()
    monkeypatch.setattr(archive,"release",lambda *_: source)
    axes = [0]
    problem = archive.problem(tmp_path, 1., tuning={"active_axes": axes})
    axes.append(1)
    assert problem["tuning"]["active_axes"] == (0,)
    with pytest.raises(ValueError):
        archive.problem(tmp_path, 1., prism_voltages_v=(True, 1.))
    with pytest.raises(ValueError, match="controls"):
        archive.problem(tmp_path, 1., tuning={"active_axes": [1, 1]})
    checked = []
    identify = mr.input_reader(lambda path: checked.append(path) or "fixture")
    external = tmp_path / "input.txt"
    external.write_text("first")
    assert identify(external) == identify(external) == "fixture" and len(checked) == 1
    external.write_text("changed")
    with pytest.raises(ValueError, match="(?i)changed"):
        identify(external)
    (tmp_path/"run-0855").mkdir()
    (tmp_path/"run-0855/oa_focus.json").write_text('{"reference_particle_id": 22}')
    inputs = archive.stage_inputs("first_prism", problem, identify=lambda _: "test")
    assert inputs["reference_id"] == 22
    assert inputs["extraction_method"] == mr.simion.EXTRACTION_METHOD
    legacy = dict(inputs, native={}, request={})
    previous = SimpleNamespace(inputs=legacy)
    assert not archive.check_archived_inputs(previous, dict(inputs, injection_method="old_unbounded_turns"))
    assert not archive.check_archived_inputs(previous, dict(inputs, phase_method="new_branch_check"))
    del legacy["extraction_method"]
    assert not archive.check_archived_inputs(SimpleNamespace(inputs=legacy), inputs)

    def forbidden(*args, **kwargs):
        raise AssertionError("detector attempted native flight or reread tracks")

    monkeypatch.setattr(mr,"trace",forbidden)
    monkeypatch.setattr(mr.trajectories,"read_trajectories",forbidden)
    with pytest.raises(ValueError):
        mr.measure("first_prism", dict(inputs, reference_id=77), stripe, tmp_path/"stripe")
    plane = mr.ObservationPlane.axial("detector", 0., "mr_entry", half_widths_m=(1.,1.))
    config = dict(base=str(tmp_path), scale=1., detector_plane=asdict(plane),
                  detector_offset_m=.1, birth_axis=(0.,0.,1.))
    result = mr.measure("detector_measurement",config,stripe,tmp_path/"stripe",recent={"stripe":tracks})
    assert result["attempt"] == "stripe"
    assert len(result["tof_s"]) == 3
    assert len(list((tmp_path/"observations").iterdir())) == 1
    # Cached arrivals must not be combined with collision evidence from another flight.
    # A cold read obtains the contact state from the matched observation alone.
    assert mr.measure("detector_measurement", config, stripe, tmp_path/"stripe") == result
    mixed = replace(tracks, work=tmp_path/"other")
    with pytest.raises(ValueError, match="(?i)trial"):
        mr.measure("detector_measurement",config,stripe,tmp_path/"stripe",recent={"stripe":mixed})
    raw = read_observations(next((tmp_path/"observations").iterdir()))[1]
    arrivals = raw.select(plane=plane, direction=-1)
    end = arrivals.ends[0]
    for wrong in (replace(end, reason=StopReason.DOMAIN_EXIT), replace(end, stop_s=None),
                  replace(end, last=replace(end.last, position_m=(0., 0., -.2))),
                  replace(end, last=replace(end.last, position_m=(2., 0., -.1)))):
        with pytest.raises(ValueError, match="(?i)same-trial solid contact"):
            detector_focus(replace(arrivals, ends=(wrong, *arrivals.ends[1:])), offset_m=.1,
                                       reference_ids=source.particle_id, birth_axis=config["birth_axis"])


def _op(kind="read", key="fixed"):
    meter = kind if kind in ("fly", "solve") else None
    def observe(work, code):
        if not meter:
            return Evidence(code == 0)
        return Evidence(code == 0, meter, 1 if code == 0 else None)

    return Operation(method="fixture.v1", kind=kind, key=key, exclusive=(), check_inputs=lambda: None,
                     prepare=lambda _: [sys.executable, "-c", "open('signal.dat','wb').write(b'value')"],
                     observe=observe,
                     collect=lambda _: Files(("signal.dat",)))


def _reserve(root, op):
    return reserve(root, op.method, op.kind, op.key, None, fresh=False, admit=_admit)[0]


def test_registered_scope_and_copy_do_not_transfer_authority(tmp_path):
    import shutil
    from msdesign.store.locations import DataRoot
    from msdesign.store.results import Reference, inventory, access, usage, record_result

    data = DataRoot.create(tmp_path/"lab")
    root = data.location("simulations", "source")
    assert not root.exists() and DataRoot.open(data.path) == data
    with pytest.raises(ValueError):
        data.location("designs", "../outside")
    run = Run(root)
    assert usage(inventory(root, ["unknown"])).unaccounted == ((batch_id(root), "unknown"),)
    first = run.submit(_op())
    again = run.submit(_op(), fresh=True)
    ref = Reference(batch_id(root), first.name)
    repeat = ref._replace(producer=again.name)
    assert first != again and usage(inventory(root, [ref, repeat, ref], verify=True)).verified_bytes == 10
    other = data.location("simulations", "other")
    Run(other)
    equal = other/"same.dat"
    equal.write_bytes((first/"signal.dat").read_bytes())
    local, = record_result(other, first.name, (("signal", None, (equal,)),), basis="external/v1", sources=())
    assert local.producer == ref.producer and local.batch != ref.batch
    assert usage(inventory(other, [local], verify=True)).verified_bytes == 5
    with pytest.raises(ValueError, match="Foreign"):
        inventory(other, [ref])
    cold = shutil.copytree(root, tmp_path/"snapshot")
    assert batch_id(cold) == ref.batch
    snapshot, = inventory(cold, [ref], verify=True)
    assert not snapshot.authoritative and snapshot.files[0].status == "unverified"
    assert usage([snapshot]).verified_bytes == 0 and usage([snapshot]).unresolved == (snapshot.files[0].path,)
    with pytest.raises(ValueError, match="authority"):
        Run(cold)
    with pytest.raises(ValueError, match="unverified"):
        with access(cold, ref):
            pytest.fail("A copy was signed without a handoff")
    data.path.rename(tmp_path/"offline")
    assert data.status == "offline"
    assert DataRoot.open(tmp_path/"offline").id == data.id
    DataRoot.create(data.path)
    assert data.status == "conflict"


def test_shared_support_and_missing_member_only_affect_actual_requirements(tmp_path):
    import os
    from msdesign.store.results import Protection, access, end_protection, inventory, protect, record_result, usage

    model = tmp_path/"drive.mph"
    model.write_bytes(b"owner")
    os.link(model, tmp_path/"alias")
    for i in range(6):
        (tmp_path/f"pa{i+1}").write_bytes(b"unit")
    field, motion, *members = record_result(tmp_path, "source-v1", (
        ("field", None, ("drive.mph",)), ("motion", None, ("alias", "drive.mph")),
        *(("response", str(i), ("drive.mph", f"pa{i}")) for i in range(1, 7))),
        basis="calibration/v1", sources=())
    size = usage(inventory(tmp_path, [field, motion, *members], verify=True))
    assert (size.referenced_bytes, size.verified_bytes, size.unresolved) == (69, 29, ())
    from msdesign.store.retention import preview
    assert not preview(tmp_path, [field], remove=[model]).potential_by_volume
    linked = preview(tmp_path, [motion], remove=[model, tmp_path/"alias", model])
    assert linked.potential_by_volume == ((model.stat().st_dev, 5),)
    whole = members[0]._replace(member=None)
    first = Protection(members[0], "EI", "repeat", "electrode-1/v1", "reuse")
    all_six = Protection(whole, "alignment", "continue", "stage-3")
    lock = Protection(motion, "operator", "archive", "release-v1", "lock")
    for requirement in (first, first, all_six, lock):
        protect(tmp_path, requirement)
    selected = preview(tmp_path, [field], remove=[model])
    assert "pinned original" in selected.blockers
    assert {p for i in selected.impacts for p in i.requirements} == {first, all_six, lock}
    with pytest.raises(ValueError):
        end_protection(tmp_path, first, stopped=False)
    assert end_protection(tmp_path, first, stopped=True)
    assert not end_protection(tmp_path, first, stopped=True)
    (tmp_path/"pa6").unlink()
    with access(tmp_path, members[0]) as files:
        assert files == (model, tmp_path/"pa1")
    selected, = inventory(tmp_path, [whole], verify=True)
    assert selected.affected == (all_six,) and usage([selected]).unresolved == (tmp_path/"pa6",)
    assert set(selected.files[0].protections) == {all_six, lock}
    with pytest.raises(KeyError):
        inventory(tmp_path, [whole._replace(member="particle-53")])
    with pytest.raises(KeyError):
        record_result(tmp_path, "loop", (("x", None, ("alias",)),), basis="v2",
                      sources=(whole._replace(producer="loop"),))
    with pytest.raises(ValueError):
        protect(tmp_path, all_six)
    with pytest.raises(ValueError):
        record_result(tmp_path, "bad", (("x", None, ("../other",)),), basis="v1", sources=())


def test_replica_identity_and_collective_loss(tmp_path, monkeypatch, private_volume):
    import shutil
    from pathlib import Path
    from msdesign.execution.space import Space, SpaceError
    from msdesign.store.locations import DataRoot
    from msdesign.store.results import Protection, access, protect, record_result, register_replica
    from msdesign.store.retention import preview

    root = tmp_path/"producer"
    root.mkdir()
    model, table = root/"drive.mph", root/"table"
    model.write_bytes(b"field")
    table.write_bytes(b"data")
    field, readback = record_result(root, "one", (("field", None, (model, table)),
                                                 ("samples", None, (table,))), basis="v1", sources=())
    archive = DataRoot.create(tmp_path/"vault")
    base = archive.path/field.batch
    base.mkdir()
    backup = base/model.name
    backup.write_bytes(b"wrong")
    shutil.copyfile(table, base/table.name)
    with pytest.raises(ValueError, match="content"):
        register_replica(root, field, archive)
    shutil.copyfile(model, backup)
    register_replica(root, readback, archive)
    assert preview(root, [field], remove=[model]).blockers
    register_replica(root, field, archive)
    # Distinct results use the same table, including on the replica.
    from msdesign.store import results
    checked = []
    info = results.file_info
    with monkeypatch.context() as patch:
        patch.setattr(results, "file_info", lambda p: checked.append(p) or info(p))
        for _ in range(2):
            assert preview(root, [field, readback]).occupied.verified_bytes == 18
            assert len(checked) == len(set(checked)) == 4
            checked.clear()
    with monkeypatch.context() as patch:
        old = Path.open
        def guarded(p, *args, **kw):
            assert p.suffix != ".mph"
            return old(p, *args, **kw)
        patch.setattr(Path, "open", guarded)
        register_replica(root, field, archive)
        first = preview(root, [field], remove=[model])
        assert not first.blockers and first.restore_bytes == 9
        assert preview(root, [field], remove=[backup]).blockers == ()
        assert preview(root, [field], remove=[model], required=[model]).blockers
        assert preview(root, [field], remove=[root/"unknown"]).restore_bytes is None
        assert Space().preview_restore(first, root, scratch={root: 14})[0]["peak"] == 23
        assert first.impacts[0].before.independent == 1
        known = preview(root, [field], devices={root.stat().st_dev: 0})
        assert known.impacts[0].before.unknown_volumes == ()
        both = preview(root, [field, readback], remove=[model, backup, backup])
        assert both.blockers and both.occupied.verified_bytes == 18
        with pytest.raises(SpaceError):
            Space().preview_restore(both, root, scratch={})
        assert both.impacts[1].after.status == "original"
        claim = protect(root, Protection(field, "paper", "review", "v1", policy="formal", online=False))
        changed = preview(root, [field], remove=[model])
        assert changed != first and changed.blockers and changed.impacts[0].requirements == (claim,)
    other, = record_result(root, "two", (("report", None, (table,)),), basis="v2", sources=(readback,))
    affected = preview(root, [readback], remove=[table])
    assert other in {r.selection for r in affected.records} and "no remaining verified set" in affected.blockers
    alternate = preview(root, [readback], remove=[base/table.name])
    assert affected.selected == (table,) and alternate.blockers == ("insufficient independent sets",)
    register_replica(root, other, archive)
    hold = protect(root, Protection(other, "second", "report", "v2", policy="formal"))
    report = preview(root, [readback], remove=[base/table.name])
    assert "insufficient independent sets" in report.blockers
    assert hold in {p for impact in report.impacts for p in impact.requirements}
    model.unlink()
    with access(root, field, replica=archive) as files:
        assert files[0] == backup
    if sys.platform == "win32":
        with access(root, readback), pytest.raises(PermissionError):
            table.write_bytes(b"changed")
        table.write_bytes(b"changed")
    else:
        with pytest.raises(ValueError, match="changed during read"), access(root, readback):
            table.write_bytes(b"changed")
    newer, = record_result(root, "newer", (("new", None, (table,)),), basis="v3", sources=())
    for refs in ([newer, readback], [readback, newer]):
        conflict = preview(root, refs, remove=[table])
        assert conflict.unresolved == (table,) and not conflict.potential_by_volume
    (tmp_path/"alias").hardlink_to(backup)
    assert preview(root, [field]).impacts[0].before.status == "incomplete"
    archive.path.rename(tmp_path/"offline")
    lost = preview(root, [field])
    assert lost.impacts[0].before.status == "reconnect"
    DataRoot.create(archive.path)
    swapped = preview(root, [field])
    assert swapped.impacts[0].before.status == "incomplete"
    assert swapped.replicas[0][1].files[0].status == "conflict"


def test_member_handoff_and_shared_hold(tmp_path):
    from msdesign.store.results import (Reference, bind_published, bindings, end_protection, inventory)
    source, target = Run(tmp_path/"producer"), Run(tmp_path/"consumer")
    def collect(work):
        (work/"p1").write_bytes(b"first")
        (work/"p2").write_bytes(b"second")
        return Files(("signal.dat", "p1", "p2"), outputs=tuple(
            ("response", k, ("signal.dat", k)) for k in ("p1", "p2")))
    work = source.submit(replace(_op("prepare"), collect=collect))
    for key in ("p1", "p2"):
        ref = Reference(batch_id(source.root), work.name, "response", key)
        bind_published(target.root, source.root, ref, kind="prepare")
    first, second = sorted(bindings(target.root))
    assert end_protection(source.root, first, stopped=True, consumer=target.root)
    with pytest.raises(ValueError, match="Retired"):
        target.inputs.identify(work/"p1")
    for name in ("p2", "signal.dat"):
        assert target.inputs.identify(work/name).endswith("/"+name)
    assert all(f.protections == (second,) for f in inventory(source.root, [ref])[0].files)


def test_interrupted_binding_and_active_input_remain_visible(tmp_path, monkeypatch):
    from msdesign.store.results import bind_published, bindings, end_protection, inventory
    from msdesign.store.retention import preview
    source, target = Run(tmp_path/"basis"), Run(tmp_path/"consumer")
    work = source.submit(_op("prepare"))
    with pytest.raises(ValueError, match="protected"):
        target.inputs.identify(work/"signal.dat")
    before = (target.root/"index.sqlite").read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr("msdesign.store.results._register", lambda *a, **kw: sys.exit(1))
        with pytest.raises(SystemExit):
            bind_published(target.root, source.root, work.name, kind="prepare")
    assert (target.root/"index.sqlite").read_bytes() == before
    receipt = source.inputs.identify(work/"signal.dat")
    inputs = ((str(work/"signal.dat"), receipt),)
    ident, _ = reserve(source.root, "fixture", "read", "probe", None, fresh=False,
                       inputs=inputs, admit=_admit)
    ledger = source.root/"index.sqlite"
    before = ledger.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr("msdesign.store.results.file_info", lambda _: pytest.fail("Unexpected stat"))
        item, = inventory(source.root, [work.name])
    assert before == ledger.read_bytes() and item.files[0].users == (ident,)
    assert item.files[0].protections[0].owner == batch_id(target.root)
    claim, = item.files[0].protections
    pending = preview(source.root, [claim.result], remove=[work/"signal.dat"])
    assert any("Active use" in s for s in pending.blockers)
    bind_published(target.root, source.root, work.name, kind="prepare")
    bind_published(target.root, source.root, claim.result, kind="prepare", purpose="continuation")
    second = claim._replace(purpose="continuation")
    assert set(bindings(target.root)) == {claim, second}
    assert end_protection(source.root, second, stopped=True, consumer=target.root)
    assert bindings(target.root) == (claim,) and bindings(target.root, retired=True) == (second,)
    field = work/"signal.dat"
    assert target.inputs.identify(field) == receipt
    with monkeypatch.context() as patch:
        patch.setattr("msdesign.store.results._register", lambda *a, **kw: sys.exit(1))
        with pytest.raises(SystemExit):
            bind_published(target.root, source.root, work.name, kind="prepare", purpose="interrupted")
    trial, _ = reserve(target.root, "fixture", "read", "scan", None, fresh=False,
                       inputs=inputs, admit=_admit)
    with pytest.raises(ValueError, match="still in use"):
        end_protection(source.root, claim, stopped=True, consumer=target.root)
    from msdesign.store.index import update_attempt
    update_attempt(target.root, trial, "reserved", "not_started")
    assert end_protection(source.root, claim, stopped=True, consumer=target.root)
    pending, = inventory(source.root, [claim.result])
    assert pending.files[0].protections == (claim._replace(purpose="interrupted"),)
    assert inventory(target.root, [trial])[0].sources == inputs
    with pytest.raises(ValueError, match="Retired"):
        target.inputs.identify(field)
    with pytest.raises(ValueError, match="Retired"):
        target.submit(replace(_op(), inputs=inputs))


def test_fresh_first_is_never_an_ordinary_hit(tmp_path):
    run = Run(tmp_path, limits={"fly": 2, "solve": 0})
    request = _op("fly")
    control = run.submit(request, fresh=True)
    first = run.submit(request)
    assert control != first == run.submit(request)
    assert run.reservations == (control.name, first.name)
    assert attempt(tmp_path, first.name)["usage"] is None
    totals = native_cost(tmp_path, (*run.reservations, first.name))
    assert totals[:6] == (2, 2, 0, 2, 0, ())
    assert totals.process_s == sum(attempt(tmp_path, k)["process_s"] for k in run.reservations)
    assert all(value >= 0 for value in (totals.prepare_s, totals.collect_s, totals.publish_s))
    with transaction(tmp_path) as db:
        db.execute("UPDATE attempts SET fresh=NULL WHERE id=?", (first.name,))
    with pytest.raises(ValueError, match="Historical"):
        run.submit(request)


def test_native_workstation_keeps_pending_root_and_observes_lifetimes(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import psutil
    from msdesign.execution import ownership

    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"host")
    a, b = (Run(tmp_path / name) for name in ("a", "b"))
    op = _op()
    with ownership.workstation(a.root):
        with pytest.raises(RuntimeError, match="already owned"), ownership.workstation(b.root):
            pytest.fail()
        ident = _reserve(a.root, op)
    with pytest.raises(RuntimeError, match="pending"), ownership.workstation(b.root):
        pytest.fail()
    with ownership.workstation(a.root, recovering=True):
        a.reconcile(ident, op, started=False, evidence="No command issued")
    with ownership.workstation(b.root):
        pid = os.getpid()
        ownership.check_idle((), pid=pid, created=0.)
        with pytest.raises(RuntimeError, match="still running"):
            ownership.check_idle((), pid=pid, created=psutil.Process(pid).create_time())
        with pytest.raises(RuntimeError, match="earlier research"):
            ownership.check_idle((psutil.Process(pid).name(),))
        with pytest.raises(RuntimeError, match="workspace still in use"):
            ownership.check_idle((), work=Path.cwd())


def test_native_dispatch_preserves_work_and_separates_reuse_from_capacity(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch
    from msdesign.execution import NativeJob, SpaceError
    from msdesign.execution.resources import Resources

    run = Run(tmp_path, limits={"fly": 4, "solve": 0})
    full = Resources(3, 20, 40)
    options = dict(slots={"fixture": 2}, maximum=2, verified=2, budget=full, available=lambda: full)
    job = NativeJob(_op("fly"), 10, 20)
    other = replace(job, operation=replace(_op("fly", "other"), cores=2))
    with pytest.raises(PermissionError, match="cores"):
        run.scope("fly", cores=2).send(job.operation)
    assert run.preview(other, instances=2, slots=options["slots"], budget=full, available=lambda: full).additional == 1
    subset = replace(job, operation=replace(job.operation, key="fixed:subset", coverage=("fixed", lambda w: True)))
    a, member, b, c = run.independent([job, subset, other, job], **options)
    assert a == member == c != b and run.reservations == (a.name, b.name)
    blocked = dict(options, available=lambda: Resources(1, 0, 0))
    assert run.independent([job], **blocked) == (a,)
    with pytest.raises(RuntimeError, match="capacity"):
        run.independent([replace(job, fresh=True)], **blocked)
    assert run.progress().limiting and len(run.reservations) == 2

    def deny(_):
        assert run.progress().state == "running"
        with pytest.raises(RuntimeError, match="already dispatching"):
            run.submit(job.operation)
        raise SpaceError("Preparation exhausted scratch")

    refused = replace(job, operation=replace(_op("fly", "denied"), prepare=deny))
    with pytest.raises(SpaceError, match="scratch"):
        run.independent([replace(job, fresh=True), refused], **options)
    assert [attempt(tmp_path, k)["status"] for k in run.reservations[-2:]] == ["published", "not_started"]
    assert native_cost(tmp_path, run.reservations).fly_charged == 3
    with pytest.raises(RuntimeError, match="explicit retry"):
        run.independent([refused], **options)

    submit = ThreadPoolExecutor.submit

    def no_waiter(pool, *args):
        submit(pool, *args)  # A sibling can pick up the task despite a failed submit.
        raise RuntimeError("No waiting thread")

    monkeypatch.setattr(ThreadPoolExecutor, "submit", no_waiter)
    with patch.object(run, "_wait", wraps=run._wait) as observer, pytest.raises(RuntimeError, match="waiting thread"):
        run.independent([replace(job, fresh=True), replace(other, fresh=True)], **options)
    observer.assert_called_once()
    assert not run.progress().active and len(run.reservations) == 5
    assert attempt(tmp_path, run.reservations[-1])["status"] == "published"
    assert native_cost(tmp_path, run.reservations).fly_starts == 4
    run.pause()
    assert run.progress().state == "paused"
    run.resume()
    run.stop()
    assert run.independent([job], **options) == () and not run.progress().active


def test_process_observation_is_optional_and_outside_the_request(tmp_path, monkeypatch):
    import psutil
    from msdesign.store.index import decode
    run = Run(tmp_path, sample_interval_s=.02)
    child = "import time; time.sleep(.3)"
    program = (f"import sys,subprocess; subprocess.run([sys.executable,'-c',{child!r}],check=True); "
               "open('signal.dat','wb').write(b'value')")
    op = replace(_op(), prepare=lambda _: [sys.executable, "-c", program])
    work = run.submit(op)
    row = attempt(tmp_path, work.name)
    usage = decode(row["usage"])
    # A Windows virtual environment may add a launcher for each interpreter.
    assert usage["processes"] >= 2 and usage["peak_rss_bytes"] > 0 and usage["cpu_s"] >= 0
    assert all(row[k] >= 0 for k in ("prepare_s", "process_s", "collect_s", "publish_s"))
    assert Run(tmp_path).submit(op) == work
    def deny(*_):
        raise psutil.AccessDenied()
    monkeypatch.setattr(psutil, "Process", deny)
    second = run.submit(_op(key="unobservable"))
    partial = decode(attempt(tmp_path, second.name)["usage"])
    assert partial["coverage"] == "partial" and partial["peak_rss_bytes"] is None


def test_write_growth_is_not_a_bound_or_a_scientific_key():
    from msdesign.execution import estimate, forecast
    from msdesign.store.codecs.grids import grid_bytes
    from msdesign.store.codecs.tables import particle_bytes

    raw, padded = grid_bytes((512, 512, 512))
    assert padded > raw == (3 << 30) + 3*512*8
    assert particle_bytes(samples=10**9)[0] == 72*10**9
    parts = (Growth("copy", 10, retained=0), Growth("output", 3, "bounded"),
             Growth("scratch", None, "unknown", final=0))
    assert estimate(parts).peak is None
    assert estimate(parts, allowance=13).peak is None
    failed = ("lost", "failed", dict(observed=40, plan=20, coverage="partial"))
    assert estimate(parts, samples=[failed]).peak is None
    with pytest.raises(ValueError):
        estimate(parts, samples=[failed], allowance=20)
    assert estimate(parts, samples=[failed], allowance=50).exploratory
    with pytest.raises(ValueError, match="below"):
        estimate([Growth("save", None, "unknown", final=100)], allowance=99)
    sample = ("saved", "published", dict(observed=45, plan=50, final=13, coverage="sampled"))
    one = estimate(parts, samples=[sample, failed])
    assert one.typical == 45 and one.bound is None
    assert estimate(parts[:2]).bound == 13
    assert (one.peak, one.final, one.retained, one.example) == (45, 13, 3, "saved")
    shared = estimate([Growth("base", 100, final=50)])
    assert forecast(one, 4, concurrent=2, shared=[shared]).peak == 50+2*45+2*13
    assert forecast(one, 4, concurrent=1, shared=[shared]).retained == 62
    assert forecast(one, None).peak is None
    assert forecast(estimate(parts), 0).peak == 0


def test_one_volume_decision_across_dispatchers_and_stages(tmp_path, monkeypatch):
    from msdesign.execution import ownership, space, Space, SpaceError
    from msdesign.execution.resources import capacity, Resources

    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"host")
    monkeypatch.setattr(space, "_volume", lambda p: ("second" if p == "other" else "d", 100, 10))
    a = Space(keep_free={"d": 20, "alias": 30, "other": 110}, budget=80)
    b = Space()
    view, = a.preview({"d": 60, "data": 60, "temp": 60})
    assert view["keep_free"] == 30 and view["shortfall"] == 110
    assert a.preview({"other": 1})[0]["shortfall"] == 11
    assert not (tmp_path/"host").exists()
    with pytest.raises(SpaceError), a.study({"d": 50, "other": 110}):
        pytest.fail()
    assert not b.progress()
    shared = Space(budget=80)
    with shared.study({"d": 60}):
        assert shared.preview({"other": 30})[0]["budget_shortfall"] == 10
        volumes = shared.preview({"d": 10, "other": 10})
        room = capacity(6, available=Resources(6, 6, 6), each=Resources(1, 1, 1), verified=6, volumes=volumes)
        assert room == (2, ("disk_budget",))
        with pytest.raises(SpaceError, match="budget"):
            shared._claim({"other": 21})
        shared._end(shared._claim({"d": 10, "other": 20}))
        assert shared.preview({"d": 50})[0]["budget_shortfall"] == 0
    with a.study({"d": 60}):
        assert b.preview({"d": 20})[0]["shortfall"] == 10
        with a.writing("d", Growth("block", 30)):
            assert b.preview({"d": 1})[0]["reserved"] == 60
        assert b.preview({"d": 1})[0]["reserved"] == 30
        with pytest.raises(SpaceError), a.writing("d", Growth("block", 51)):
            pytest.fail()
    token = b._claim({"d": 60})
    with pytest.raises(RuntimeError, match="alive"):
        b.reconcile(token, evidence="Premature", stopped=True)
    for current in (10, 30, 10):
        b._update(token, "d", 60, trial="sample", observed=current, credit=current)
        assert a.preview({"d": 10})[0]["reserved"] == 60-current
    b._update(token, "d", 60, trial="sample", observed=65)
    with pytest.raises(SpaceError), a.writing("d", Growth("next", 1)):
        pytest.fail()
    b._end(token)
    assert not b.progress()
    file = tmp_path/"data"
    with a.writing(file, Growth("archive", 40, "bounded")):
        file.write_bytes(b"abc")
    assert a.used == 33
    (tmp_path/"host"/"space.sqlite").rename(tmp_path/"saved.sqlite")
    with pytest.raises(RuntimeError, match="Recover"):
        b.preview({"d": 1})


@pytest.fixture
def private_volume(tmp_path, monkeypatch):
    from msdesign.execution import ownership, space
    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"host")
    monkeypatch.setattr(space, "_volume", lambda p: (str(tmp_path.stat().st_dev), 1 << 30, 0))


def test_disk_refusal_reuse_and_evidence_after_publication_interruption(tmp_path, monkeypatch, private_volume):
    from msdesign.execution import NativeJob, Space, SpaceError
    from msdesign.execution.resources import Resources
    from msdesign.store.index import decode
    from msdesign.execution import runner

    space = Space(budget=8192)
    run = Run(tmp_path/"batch", storage=space, sample_interval_s=.01)
    op = replace(_op(), growth=(Growth("output", 9000),), scale="fixture")
    full = Resources(1, 5, 5)
    with pytest.raises(SpaceError):
        run.submit(op)
    with pytest.raises(RuntimeError, match="disk_budget"):
        run.independent([NativeJob(op, 1, 1)], slots={"fixture": 1}, budget=full, available=lambda: full)
    full = Resources(2, 5, 5)
    each = NativeJob(replace(op, growth=(Growth("copy", 5000),)), 1, 1, fresh=True)
    with space.study({run.root: 8192}), pytest.raises(SpaceError):
        run.independent([each, each], maximum=2, verified=2, exact=True,
                        slots={"fixture": 2}, budget=full, available=lambda: full)
    assert not run.reservations and not space.progress()
    with monkeypatch.context() as m:
        def interrupt(*args):
            raise OSError(28, "Publication disk full")
        m.setattr(runner, "publish", interrupt)
        with pytest.raises(OSError, match="disk full"):
            run.submit(replace(op, growth=(Growth("output", 4096),)))
    ident, = run.reservations
    row = attempt(run.root, ident)
    disk = decode(row["usage"])["disk"]
    assert row["status"] == "finished" and disk["final"] == 5
    assert disk["token"] in space.progress()
    with pytest.raises(SpaceError, match="original live"):
        Run(run.root).publish_finished(ident, kind="read")
    assert attempt(run.root, ident)["status"] == "finished"
    destination = Run(run.root, storage=space).publish_finished(ident, kind="read")
    assert not space.progress() and space.used == 5
    with monkeypatch.context() as m:
        m.setattr(space, "preview", lambda _: pytest.fail("reuse touched admission"))
        assert run.submit(op) == destination
    assert run.reservations == (ident,)


def test_disk_failure_before_and_after_start_preserves_distinct_facts(tmp_path, private_volume):
    from msdesign.store.index import decode

    def full(work):
        (work/"part").write_bytes(b"abc")
        raise OSError(28, "Disk full")

    run = Run(tmp_path, limits={"fly": 1, "solve": 0})
    op = replace(_op("fly"), growth=(Growth("data", 10),), scale="raw")
    with pytest.raises(OSError):
        run.submit(replace(op, prepare=full))
    program = "open('part','wb').write(b'a'*4096); raise OSError(28,'Disk full')"
    with pytest.raises(RuntimeError, match="failed"):
        run.submit(replace(op, key="another", prepare=lambda _: [sys.executable, "-c", program],
                           observe=lambda *_: Evidence(False, "fly", 1)))
    a, b = (attempt(tmp_path, i) for i in run.reservations)
    assert (a["status"], a["charge"], b["status"], b["charge"]) == ("not_started", 0, "failed", 1)
    assert decode(a["usage"])["disk"]["final"] == 3 and not run.space.progress()
    assert (tmp_path/"work"/b["id"]/"part").stat().st_size == 4096
    plan = run.space.estimate(tmp_path, op)
    assert plan.peak is None and plan.observed >= 4096


def test_solver_workspace_history_needs_comparable_headroom(tmp_path, private_volume, monkeypatch):
    from msdesign.execution import Space, SpaceError, runner
    from msdesign.execution.resources import Resources

    op = replace(_op("solve"), growth=(Growth("matrix", None, "unknown"),), scale="fixed")
    policy = Space(exploration={op.method: 4096})
    run = Run(tmp_path, limits={"fly": 0, "solve": 1}, storage=policy)
    room = lambda: Resources(2, 4096, 8192)
    monkeypatch.setattr(runner, "local_budget", room)
    with pytest.raises(SpaceError):
        run.submit(replace(op, method="other"))
    assert not run.reservations
    run.submit(op)
    assert policy.estimate(tmp_path, op, available=room).typical == 5
    assert policy.estimate(tmp_path, op, available=room, instances=2).exploratory
    assert policy.estimate(tmp_path, op, available=lambda: Resources(2, 2048, 8192)).exploratory


def test_resources_bound_new_work_without_subtracting_resident_memory_twice(tmp_path):
    from msdesign.execution.resources import Resources, Timing, capacity
    from msdesign.execution.local import Local, _credit
    # An idle sibling's resident pages cannot pay for growth in the next worker.
    assert _credit([50, 50], 100, 1) == (50, 50)
    assert _credit([120, 50], 100, 2) == (150, 20)
    inputs = dict(available=Resources(12, 65, 110), each=Resources(2, 20, 30),
                  active=Resources(4, 40, 60), pending=Resources(0, 5, 20), running=2)
    assert capacity(10, **inputs).additional == 0
    assert capacity(10, verified=8, **inputs).additional == 3
    assert capacity(10, verified=8, **inputs, budget=Resources(6, 120, 170)).additional == 1
    assert capacity(10, verified=8, **inputs, budget=Resources(12, 120, 109)).additional == 0
    disks = [dict(free=120, reserved=10, keep_free=70, peak=21)]
    assert capacity(10, verified=8, **inputs, volumes=disks).limiting == ("disk",)
    disks = [dict(free=90, reserved=0, keep_free=0, peak=n, budget_left=50) for n in (10, 20)]
    assert capacity(10, verified=8, **inputs, volumes=disks).additional == 1
    inputs["each"] = Resources(2, 20, None)
    assert capacity(10, verified=8, **inputs).additional == 0
    with pytest.raises(ValueError):
        Resources(True, 20, 30)
    timing = Timing(.02, .001, .6)
    assert timing.workers(10, 4) == 1 and timing.workers(1000, 4) == 4
    assert timing.batch(2, 4, maximum=20, overhead_fraction=.01) == 1
    assert timing.batch(500, 4, maximum=20, overhead_fraction=.01) == 5
    with pytest.raises(ValueError):
        Local(workers=2, each=Resources(1, 10, 12))
    options = dict(workers=2, verified=2, each=Resources(1, 10, 12),
                   available=lambda: Resources(2, 20, 24))
    with Local(**options, space={tmp_path: 1 << 60}) as local, pytest.raises(RuntimeError, match="disk"):
        list(local.run(abs, [(0, -1), (1, -2)]))
    assert local.progress().submitted == 0


def _separate(value):
    from msdesign.execution.local import Local
    if value == "crash":
        import os
        from multiprocessing import parent_process
        assert parent_process() is not None
        os._exit(13)  # Only the dedicated test child.
    if value == "nested":
        with Local() as local:
            return next(local.run(abs, [(0, -1)]))
    if value == "native":
        Run(None)
    if value == "interrupt":
        raise KeyboardInterrupt
    return value


def test_local_crash_preserves_owners_and_never_retries(tmp_path, private_volume):
    from msdesign.execution.local import Local
    from msdesign.execution.resources import Resources
    from msdesign.store.workpoints import LocalResults, local_results
    contract = tmp_path, "stages", {"method": "test-v1", "design": "A"}
    settings = dict(each=Resources(1, 200 << 20, 600 << 20), available=lambda: Resources(2, 2**30, 2**31))
    journal = LocalResults(*contract)
    with Local(workers=1, journal=journal, space={tmp_path: 16}, **settings) as local:
        rows = list(local.run(_separate, enumerate([0, "nested", "native", "crash", 4])))
    assert not local.storage.progress() and local.storage.used == 64
    assert [row[2] for row in local_results(*contract)] == ["completed", "failed", "failed", "unknown"]
    assert rows[0].result() == 0 and isinstance(rows[1].error, RuntimeError)
    assert isinstance(rows[2].error, PermissionError) and local.progress().unknown == 1
    continued = LocalResults(*contract, continue_existing=True)
    with pytest.raises(RuntimeError, match="unknown"):
        continued.claim(3, "crash")
    with pytest.raises(ValueError, match="Stale"):
        journal.complete(3, 95)
    with pytest.raises(ValueError, match="Changed"):
        continued.claim(0, 2)
    with pytest.raises(ValueError, match="inputs"):
        LocalResults(tmp_path, "stages", {"design": "B"}, continue_existing=True)
    with Local(workers=2, probe=True, journal=continued, **settings) as local:
        got = {r.key: r for r in local.run(_separate, [(0, 0), (4, 4), (5, 5)])}
    assert got[0].recovered and got[5].result() == 5 and local.progress().submitted == 2
    assert sum(v for _, _, status, v in local_results(*contract) if status == "completed") == 9
    with Local(journal=continued, workers=2, verified=2, space={tmp_path: 16}, **settings) as local:
        with pytest.raises(KeyboardInterrupt):
            list(local.run(_separate, [(6, "interrupt"), (7, "interrupt")]))
    assert [r[2] for r in local_results(*contract)[-2:]] == ["unknown", "unknown"]
    assert local.progress().outstanding == 0 and not local.storage.progress() and local.storage.used == 32


def test_interrupted_publication_remains_unconfirmed(tmp_path):
    from msdesign.execution.local import Local
    from msdesign.store.workpoints import LocalResults, local_results
    spec = tmp_path, "map", {"version": "1"}
    journal = LocalResults(*spec)
    with Local(journal=journal) as local:
        rows = list(local.run(lambda x: object(), enumerate([0, 1])))
    assert len(rows) == local.progress().unknown == 1
    assert local_results(*spec) == ((0, 0, "unconfirmed", None),)
    reopened = LocalResults(*spec, continue_existing=True)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        reopened.claim(0, 0)
    with pytest.raises(ValueError, match="foreign"):
        reopened.complete(0, "unrelated")

    def verify(key, ref):
        assert (tmp_path / ref).read_bytes() == bytes([key])

    spec = tmp_path, "product", {"method": "reference-v1"}
    with Local(journal=LocalResults(*spec), verify=verify) as local:
        row, = local.run(str, [(3, "track")])
    assert isinstance(row.error, FileNotFoundError) and local_results(*spec)[0][2] == "produced"
    (tmp_path / "track").write_bytes(bytes([3]))
    with Local(journal=LocalResults(*spec, continue_existing=True), verify=verify) as local:
        old, = local.run(str, [(3, "track")])
    assert old.recovered and local.progress().submitted == 0 and local_results(*spec)[0][2] == "completed"
    with pytest.raises(ValueError, match="Changed"):
        LocalResults(*spec, continue_existing=True).claim(3, "track")


def test_local_control_drains_and_stops_at_a_safe_boundary():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from msdesign.execution.local import Local

    running, release = Event(), Event()
    def slow(key):
        running.set()
        assert release.wait(5)
        return key

    with Local() as local, ThreadPoolExecutor(1) as gui:
        items = enumerate(range(4))
        tasks = local.run(slow, items)
        first = gui.submit(next, tasks)
        assert running.wait(5)
        local.pause()
        assert local.progress().state == "pausing"
        release.set()
        assert first.result().result() == 0
        assert local.progress().state == "paused"
        local.resume()
        assert next(tasks).key == 1
        local.stop()
        assert list(tasks) == []
        assert next(items) == (2, 2)
    assert local.progress().submitted == local.progress().completed == 2
    with Local() as local:
        local.stop()
        with pytest.raises(RuntimeError):
            list(local.run(abs, [(1, -1)]))
        assert local.progress().submitted == 0


def test_dispatch_cannot_multiply_resources_in_the_controller(tmp_path):
    from msdesign.execution.local import Local
    run = Run(tmp_path)
    with Local() as outer, Local() as inner:
        def mixed(value):
            return run.submit(_op()) if value else next(inner.run(abs, [(0, -1)]))

        rows = list(outer.run(mixed, enumerate([0, 1])))
        assert len(rows) == 2
        for row in rows:
            with pytest.raises(RuntimeError, match="already dispatching"):
                row.result()
        assert not run.reservations and inner.progress().submitted == 0
    assert run.submit(_op()).is_dir()


def test_capacity_drop_stops_new_dispatch_and_early_exit_keeps_ready_work(tmp_path):
    from msdesign.execution.local import Local
    from msdesign.execution.resources import Resources
    from msdesign.store.workpoints import LocalResults, local_results
    spec = tmp_path, "pause", {"method": "abs-v1"}
    room = Resources(2, 2**30, 2**31)
    settings = dict(each=Resources(1, 256 << 20, 768 << 20), available=lambda: room, workers=2, probe=True)
    with Local(journal=LocalResults(*spec), **settings) as local:
        stream = local.run(abs, enumerate(range(-5, 0)))
        next(stream)
        assert local.progress().submitted == 2
        room = Resources(0, 0, 0)
        next(stream)
        with pytest.raises(RuntimeError, match="capacity"):
            next(stream)
    assert len(local_results(*spec)) == 2
    with Local(journal=LocalResults(*spec, continue_existing=True),
               **dict(settings, available=lambda: pytest.fail("recovery requested resources"))) as local:
        assert next(local.run(abs, [(0, -5)])).recovered
    with Local(journal=LocalResults(*spec, continue_existing=True), each=settings["each"],
               verified=2, available=lambda: room) as local, pytest.raises(RuntimeError, match="capacity"):
        list(local.run(abs, [(2, -3)], count=1))
    assert len(local_results(*spec)) == 2
    room = Resources(2, 2**30, 2**31)
    with Local(journal=LocalResults(*spec, continue_existing=True), **settings) as local:
        stream = local.run(abs, enumerate(range(-5, 0)))
        assert next(stream).recovered and next(stream).recovered
        next(stream)
    assert [r[-1] for r in local_results(*spec)] == [5, 4, 3, 2]
    assert local.progress().outstanding == 0


def test_read_scope_rejects_other_actions_before_reservation_and_expires_on_failure(tmp_path):
    run = Run(tmp_path, limits={"fly": 2, "solve": 2})
    with pytest.raises(ValueError):
        run.scope("read", compile_first=True, retry_of="")
    scope = run.scope("read", compile_first=True)
    for kind in ("solve", "fly", "read", "prepare"):
        with pytest.raises(PermissionError):
            scope.send(_op(kind))
    with read_index(tmp_path) as db:
        assert not db.execute("SELECT id FROM attempts").fetchall()
    scope.send(_op("compile"))
    for kind in ("compile", "solve", "fly"):
        with pytest.raises(PermissionError):
            scope.send(_op(kind))
    assert (scope.send(_op("read")) / "signal.dat").read_bytes() == b"value"
    with pytest.raises(PermissionError):
        scope.send(_op("read"))
    failed = run.scope("read", compile_first=True)
    with pytest.raises(FileNotFoundError):
        failed.send(replace(_op("compile", "broken"), collect=lambda _: Files(("missing",))))
    for kind in ("compile", "read"):
        with pytest.raises(PermissionError):
            failed.send(_op(kind))


def test_scoped_replicate_reuses_compiler_but_binds_only_the_solve(tmp_path):
    from msdesign.store.index import Candidate
    from msdesign.store.workpoints import candidate_attempts

    run = Run(tmp_path, limits={"fly": 0, "solve": 2})
    for i in range(3):
        scope = run.scope("solve", compile_first=True, candidate=Candidate("plate", 80, i),
                          upstream="plates", fresh=i == 2)
        compiled = scope.send(_op("compile"))
        if i == 0:
            original = compiled
        assert compiled == original
        scope.send(_op("solve"))
    a, same, check = candidate_attempts(tmp_path, "plate", evaluation="speed")
    assert a.attempt == same.attempt != check.attempt and same.reused and not check.reused
    assert all(r.kind == "solve" and r.upstream == "plates" for r in (a, same, check))


def test_candidate_binds_exact_request_and_independent_scan_parameters(tmp_path):
    from msdesign.store.index import Candidate
    from msdesign.store.workpoints import candidate_attempts, record_analysis

    run = Run(tmp_path)
    params = {"offset_m": [0., .002], "mesh": 5}
    candidate = Candidate("alignment", params)
    params["offset_m"][1] = .005
    request = _op("prepare")
    path = run.submit(request, candidate=candidate, upstream="layout")
    assert run.submit(request, candidate=candidate, upstream="layout") == path
    for other in (replace(request, method="changed"), replace(request, key="new")):
        with pytest.raises(ValueError, match="(?i)candidate"):
            run.submit(other, candidate=candidate, upstream="layout")
    with read_index(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 1
    with transaction(tmp_path) as db:
        db.execute("UPDATE candidates SET method='wrong'")
    with pytest.raises(ValueError, match="(?i)ambiguous"):
        record_analysis(tmp_path, candidate, path.name, {"area": 4}, evaluation="area")
    with transaction(tmp_path) as db:
        db.execute("UPDATE candidates SET method=?", (request.method,))
    record_analysis(tmp_path, candidate, path.name, {"area": 4}, evaluation="area")
    row, = candidate_attempts(tmp_path, "alignment", evaluation="area")
    assert row.candidate.parameters == {"mesh": 5, "offset_m": (0., .002)}
    assert (row.attempt, row.status, row.kind, row.upstream) == (path.name, "published", "prepare", "layout")
    another = replace(candidate, case={"position": 2})
    assert run.submit(request, candidate=another, upstream="layout") == path
    separate = replace(candidate, case={"position": 3, "replica": 1})
    new = run.submit(request, candidate=separate, fresh=True, upstream="layout")
    assert new != path
    assert run.submit(request, candidate=separate, upstream="layout") == new
    with pytest.raises(ValueError, match="changed before binding"):
        reserve(tmp_path, request.method, request.kind, request.key, "layout", candidate=separate,
                fresh=False, admit=_admit, expected=path.name)
    with pytest.raises(ValueError, match="changed before binding"):
        reserve(tmp_path, request.method, request.kind, request.key, "layout", candidate=replace(candidate, case={}),
                fresh=False, admit=_admit, expected=new.name)
    a, b, c = candidate_attempts(tmp_path, "alignment", evaluation="area")
    assert (a.reused, b.reused, c.reused) == (False, True, False)
    assert a.request_key == b.request_key == c.request_key == request.key
    assert len({r.attempt for r in (a, b, c)}) == 2
    assert a.analysis is b.analysis
    assert a.analysis == b.analysis == {"area": 4} and c.analysis is None
    record_analysis(tmp_path, another, path.name, 0, evaluation="loss")
    assert [r.analysis for r in candidate_attempts(tmp_path, "alignment", evaluation="loss")] == [0, 0, None]
    with transaction(tmp_path) as db:
        db.execute("UPDATE candidates SET upstream='wrong' WHERE attempt=?", (new.name,))
    wrong = candidate_attempts(tmp_path, "alignment", evaluation="area")[-1]
    assert wrong.attempt is wrong.status is wrong.analysis is None


def test_independent_repeat_cannot_retry_a_failed_request(tmp_path):
    run = Run(tmp_path, limits={"fly": 1, "solve": 0})
    op = _op("fly")
    ident = _reserve(tmp_path, op)
    run.reconcile(ident, op, started=False, evidence="no process")
    with pytest.raises(RuntimeError, match="failed trials"):
        run.scope("fly", fresh=True).send(op)
    with pytest.raises(ValueError):
        run.submit(op, fresh=True, retry_of=ident)
    with pytest.raises(RuntimeError, match="failed trials"):
        run.submit(op, upstream="other", retry_of=ident)
    retry = run.scope("fly", retry_of=ident).send(op)
    assert attempt(tmp_path, retry.name)["retry_of"] == ident
    assert attempt(tmp_path, ident)["status"] == "not_started"
    assert run.submit(op) == retry
    with pytest.raises(RuntimeError, match="failed trials"):
        run.submit(op, retry_of=ident)


def test_native_recovery_and_exact_generation(tmp_path, monkeypatch):
    run = Run(tmp_path, limits={"fly": 1, "solve": 1})
    op = _op()
    first = run.submit(op)
    assert run.submit(op) == first
    assert run.submit(op, fresh=True) != first
    assert run.submit(replace(op, method="another.v1")) != first
    assert Run(tmp_path).submit(op) == asset(tmp_path, first.name) == first
    (first/"signal.dat").write_bytes(b"changed")
    with pytest.raises(ValueError, match="(?i)changed"):
        run.submit(op)
    pending = _op("fly")
    ident = _reserve(tmp_path, pending)
    with pytest.raises(RuntimeError, match="(?i)pending"):
        run.submit(_op("solve"))
    with pytest.raises(ValueError, match="(?i)mismatch"):
        run.reconcile(ident, op, started=False, evidence="wrong method")
    run.reconcile(ident, pending, started=False, evidence="stopped before launch")
    assert attempt(tmp_path, ident)["charge"] == 0
    with pytest.raises(RuntimeError, match="(?i)failed trials"):
        run.submit(pending)
    pending = replace(pending, key="another")
    broken = replace(_op("solve"), collect=lambda _: Files(("absent",)))
    with pytest.raises(FileNotFoundError):
        run.submit(broken)
    with read_index(tmp_path) as db:
        assert tuple(db.execute("SELECT completed,starts,charge,status FROM attempts WHERE kind='solve'").fetchone()) == (1, 1, 1, "failed")
    with pytest.raises(RuntimeError, match="(?i)failed trials"):
        run.submit(broken)
    with pytest.raises(RuntimeError, match="(?i)budget"):
        run.submit(_op("solve", "other"))
    with monkeypatch.context() as m:
        m.setattr("msdesign.execution.runner.publish", lambda *_: sys.exit(1))
        with pytest.raises(SystemExit):
            run.submit(pending)
    with read_index(tmp_path) as db:
        ident, = db.execute("SELECT id FROM attempts WHERE status='finished'").fetchone()
    with pytest.raises(ValueError, match="(?i)completion evidence"):
        run.publish_finished(ident, kind="solve")
    assert attempt(tmp_path, ident)["status"] == "finished"
    work = tmp_path / "work" / ident
    published = tmp_path / "results" / ident
    published.parent.mkdir(exist_ok=True)
    work.rename(published)
    assert Run(tmp_path).submit(pending) == published


@pytest.mark.parametrize("when, expected, starts", [("prepare", "not_started", 0), ("running", "failed", 1)])
def test_changed_input_cannot_be_published_or_erase_a_launch(tmp_path, when, expected, starts):
    from msdesign.adapters.desktop import BoundFiles

    run = Run(tmp_path, limits={"fly": 1, "solve": 0})
    source = tmp_path/"seed"
    source.write_bytes(b"first")
    files = BoundFiles(run.inputs.identify)
    key = files.identify(source)

    def prepare(work):
        if when == "prepare":
            source.write_bytes(b"replaced")
        return [sys.executable, "-c", "open('../../seed','wb').write(b'changed'); open('signal.dat','wb').write(b'ok')"]

    with pytest.raises(ValueError, match="(?i)input changed"):
        run.submit(replace(_op("fly", key), prepare=prepare, check_inputs=files.check))
    with read_index(tmp_path) as db:
        row, = db.execute("SELECT status,charge,products FROM attempts")
    assert tuple(row) == (expected, starts, None)


def test_saved_model_survives_failed_extraction_without_republishing_or_resigning(tmp_path):
    from msdesign.store.assets import saved_output
    from msdesign.store.results import Reference, access
    from msdesign.store.retention import preview
    run = Run(tmp_path, limits={"fly": 0, "solve": 1})
    op = replace(_op("solve"), observe=lambda *_: Evidence(True, "solve", 1, ("signal.dat",)),
                 collect=lambda _: Files(("missing.dat",)))
    with pytest.raises(FileNotFoundError):
        run.submit(op)
    work, = tmp_path.glob("work/*")
    ident = work.name
    assert saved_output(tmp_path, ident, kind="solve") == work
    saved = Reference(batch_id(tmp_path), ident, "saved")
    assert not preview(tmp_path, [saved]).blockers and preview(tmp_path, [ident]).blockers
    with access(tmp_path, saved) as files:
        assert files == (work/"signal.dat",)
    with pytest.raises(ValueError, match="published"):
        with access(tmp_path, Reference(batch_id(tmp_path), ident)):
            pytest.fail("Failed extraction published")
    assert run.inputs.identify(work/"signal.dat") == f"managed:{batch_id(tmp_path)}/{ident}/signal.dat"
    with pytest.raises(FileNotFoundError):
        asset(tmp_path, ident)
    with pytest.raises(RuntimeError, match="(?i)failed trials"):
        run.submit(op)
    (work/"signal.dat").write_bytes(b"replaced")
    run.reconcile(ident, op, started=True, evidence="failed output")
    with pytest.raises(ValueError, match="(?i)changed"):
        saved_output(tmp_path, ident, kind="solve")
    with pytest.raises(ValueError, match="(?i)changed"):
        run.inputs.identify(work/"signal.dat")


def test_interrupted_observers_account_for_every_process_before_return(tmp_path, monkeypatch, private_volume):
    from threading import Barrier
    from msdesign.execution import NativeJob
    from msdesign.execution.resources import Resources

    run = Run(tmp_path)
    wait, pair = run._wait, Barrier(2, timeout=10)

    def interrupt(running):
        wait(running)
        pair.wait()
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "_wait", interrupt)
    jobs = [NativeJob(replace(_op(key=k), growth=(Growth("out", 4096),)), 1, 1) for k in ("a", "b")]
    room = Resources(2, 1 << 30, 2 << 30)
    with pytest.raises(BaseExceptionGroup) as errors:
        run.independent(jobs, maximum=2, verified=2, slots={"fixture": 2}, budget=room, available=lambda: room)
    assert len(errors.value.exceptions) == 2 and not run.progress().active
    assert len(run.space.progress()) == 2
    for ident, job in zip(run.reservations, jobs, strict=True):
        assert attempt(tmp_path, ident)["status"] == "unknown"
        run.reconcile(ident, job.operation, started=True, evidence="Test process exited before interruption")
    assert not run.space.progress() and run.space.used == 10


def test_wait_limit_keeps_live_writer_and_blocks_early_recovery(tmp_path, monkeypatch, private_volume):
    import subprocess
    with pytest.raises(ValueError):
        Run(tmp_path, wait_s=float("nan"))
    run = Run(tmp_path, wait_s=.02, sample_interval_s=.01)
    launched = []
    start = subprocess.Popen
    def launch(*args, **kwargs):
        child = start(*args, **kwargs)
        if kwargs.get("cwd"):
            launched.append(child)
        return child
    monkeypatch.setattr(subprocess, "Popen", launch)
    program = """
import pathlib, time
p = pathlib.Path('signal.dat')
p.write_bytes(b'partial')
for _ in range(500):
    if pathlib.Path('done').exists():
        break
    time.sleep(.01)
p.write_bytes(b'final')
"""
    op = replace(_op(), prepare=lambda _: [sys.executable, "-c", program], growth=(Growth("file", 4096),),
                 observe=lambda w, _: Evidence((w/"signal.dat").exists()))
    if sys.platform == "win32":
        shared = tmp_path/"shared.dat"
        shared.write_bytes(b"original")
        op = replace(op, inputs=((str(shared), run.inputs.identify(shared)),), read_only=(shared,))
    with pytest.raises(subprocess.TimeoutExpired):
        run.submit(op)
    work, = tmp_path.glob("work/*")
    ident = work.name
    row = attempt(tmp_path, ident)
    assert row["status"] == "unknown" and '"coverage":"partial"' in row["usage"]
    cost = native_cost(tmp_path, [ident])
    assert cost.unresolved == (ident,) and cost.process_s is None
    assert next(iter(run.space.progress().values()))["trial"] == ident
    try:
        if op.read_only:
            with pytest.raises(PermissionError):
                shared.open("r+b").close()
        with pytest.raises(RuntimeError, match="(?i)Original process"):
            run.reconcile(ident, op, started=True, evidence="partial", complete=True)
        with pytest.raises(RuntimeError, match="(?i)pending"):
            run.submit(op, fresh=True)
    finally:
        (work/"done").touch()
        assert launched[0].wait(timeout=10) == 0
    saved = run.reconcile(ident, op, started=True, evidence="stopped", complete=True)
    if op.read_only:
        shared.open("r+b").close()
    assert (saved/"signal.dat").read_bytes() == b"final" and len(launched) == 1
    assert not run.space.progress() and run.space.used == 5


def test_reconcile_requires_matching_request_and_keeps_completion_evidence(tmp_path):
    from msdesign.adapters.comsol.batch import _observe as _observe_solve
    from msdesign.store.index import update_attempt

    run = Run(tmp_path, limits={"fly": 0, "solve": 1})
    op = replace(_op("solve"), observe=partial(_observe_solve, operation="plate-solve"))
    ident = _reserve(tmp_path, op)
    update_attempt(tmp_path, ident, "reserved", "running")
    work = tmp_path / "work" / ident
    work.mkdir(parents=True)
    (work/"signal.dat").write_bytes(b"value")
    log = work/"process.log"
    log.write_bytes(b"MSDESIGN_COMSOL_SOLVE_START\n")
    with pytest.raises(ValueError, match="(?i)completion evidence"):
        run.reconcile(ident, op, started=True, evidence="partial", complete=True)
    log.write_bytes(log.read_bytes()+b"MSDESIGN_COMSOL_SAVED=plate.mph\nMSDESIGN_COMSOL_COMPLETE\n")
    def stale():
        raise ValueError("native input changed")

    with pytest.raises(ValueError, match="(?i)input changed"):
        run.reconcile(ident, replace(op, check_inputs=stale), started=True, evidence="stopped", complete=True)
    assert attempt(tmp_path, ident)["status"] == "running"
    path = run.reconcile(ident, op, started=True, evidence="process stopped", complete=True)
    assert run.submit(op) == path
    assert attempt(tmp_path, ident)["charge"] == 1


def test_recovery_never_signs_a_substituted_result(tmp_path, monkeypatch, private_volume):
    run = Run(tmp_path)
    with monkeypatch.context() as m:
        m.setattr("msdesign.execution.runner.publish", lambda *_: sys.exit(1))
        with pytest.raises(SystemExit):
            run.submit(replace(_op(), growth=(Growth("output", 4096),)))
    assert len(run.space.progress()) == 1
    work, = tmp_path.glob("work/*")
    (work/"signal.dat").write_bytes(b"substituted")
    with pytest.raises(ValueError, match="(?i)changed"):
        run.submit(_op())
    assert attempt(tmp_path, work.name)["status"] == "failed"
    assert not run.space.progress() and run.space.used == 5
    with pytest.raises(RuntimeError, match="(?i)failed trials"):
        run.submit(_op())


@pytest.mark.parametrize("kind,n", [("read", 1), ("solve", 2), ("solve", 0)])
def test_wrong_number_of_starts_is_quarantined(tmp_path, kind, n):
    from msdesign.adapters.comsol.batch import _observe
    run = Run(tmp_path, limits={"fly": 0, "solve": max(1, n)})
    markers = "MSDESIGN_COMSOL_SOLVE_START\nMSDESIGN_COMSOL_COMPLETE\n"*n
    op = replace(_op(kind), prepare=lambda _: [sys.executable, "-c", f"print({markers!r})"],
                 observe=partial(_observe, operation="plate-"+kind))
    with pytest.raises(RuntimeError, match="unknown"):
        run.submit(op)
    with read_index(tmp_path) as db:
        row = db.execute("SELECT * FROM attempts").fetchone()
    assert (row["status"], row["charged_kind"], row["starts"], row["charge"]) == ("unknown", "solve", n or None, max(n, 1))
    cost = native_cost(tmp_path, run.reservations)
    assert cost.unresolved == run.reservations and cost.solve_starts == n
    assert cost.solve_charged == max(1, n) and not cost.fly_charged
    with pytest.raises(ValueError):
        run.reconcile(row["id"], op, started=True, evidence="conflicting markers", complete=True)
    if n:
        with pytest.raises(ValueError):
            run.reconcile(row["id"], op, started=False, evidence="ignore launches")
    with pytest.raises(RuntimeError, match="(?i)pending trials"):
        run.submit(_op("solve", "other"))
    run.reconcile(row["id"], op, started=True, evidence="confirmed failed")
    with pytest.raises(RuntimeError, match="(?i)budget"):
        run.submit(_op("solve", "other"))


def test_no_implicit_new_budget(tmp_path):
    with pytest.raises(PermissionError):
        Run(tmp_path).submit(_op("fly"))
    Run(tmp_path, limits={"fly": 1, "solve": 0})
    with pytest.raises(ValueError):
        Run(tmp_path, limits={"fly": 2, "solve": 0})
    run = Run(tmp_path/"explicit", limits={"fly": None, "solve": 0})
    with pytest.raises(RuntimeError, match="(?i)budget"):
        run.submit(_op("solve"))
    work = run.submit(_op("fly"))
    assert attempt(run.root, work.name)["charge"] == 1


def test_frozen_inputs_bind_together_and_reuse_without_reads(tmp_path, monkeypatch):
    from msdesign.store.assets import bind_inputs, fingerprint, verify_copy
    from msdesign.store.results import bind_published, inventory, record_result
    root = tmp_path/"run"
    a, b = tmp_path/"a", tmp_path/"b"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    expected = {p: fingerprint(p) for p in (a, b)}
    run = Run(root)
    producer = Run(tmp_path/"earlier")
    work = producer.submit(_op("prepare"))
    with pytest.raises(ValueError):
        bind_inputs(run.root, {a: expected[a], b: "wrong"})
    with read_index(root) as db:
        assert not db.execute("SELECT * FROM frozen_inputs").fetchall()
    bind_inputs(run.root, expected)
    monkeypatch.setattr("msdesign.store.assets.fingerprint", lambda *_: pytest.fail("unexpected hash"))
    new = Run(root)
    bind_inputs(new.root, expected)
    assert new.inputs.identify(a) == expected[a]
    monkeypatch.setattr("msdesign.store.assets.sha256", lambda: pytest.fail("unnecessary copy hash"))
    new.inputs.stage_copy(a, tmp_path/"copy", expected=expected[a])
    assert (tmp_path/"copy").read_bytes() == a.read_bytes()
    for kind in (None, "solve"):
        with pytest.raises(ValueError, match="(?i)prerequisite"):
            bind_published(root, producer.root, work.name, kind=kind)
    original = bind_published(root, producer.root, work.name, kind="prepare")/"signal.dat"
    assert bind_published(root, producer.root, work.name, kind="prepare") == work
    record, = inventory(producer.root, [work.name])
    claim, = record.files[0].protections
    assert claim.owner == batch_id(root) and claim.result.batch == batch_id(producer.root)
    receipt = new.inputs.identify(original)

    from msdesign.execution import NativeJob, preview_native
    consuming = replace(_op("read", "protected"), inputs=((str(original), receipt),),
                        read_only=(original,) if sys.platform == "win32" else ())
    direct = new.submit(consuming)
    assert verify_copy(original, direct/"input.dat", receipt, producer="prepare", consumer="read", direct=True) == receipt
    assert new.inputs.production(original, receipt)
    assert new.inputs.production(a, expected[a]) is None
    assert new.inputs.production(a, receipt) is None
    requested = replace(consuming, key=consuming.key+":subset", coverage=(consuming.key, lambda w: w == direct))
    job = NativeJob(requested, 1, 1)
    ident, status, growth = preview_native(root, job)
    assert (ident, status, growth.peak) == (direct.name, "published", 0)
    assert new.submit(requested) == direct
    assert preview_native(root, replace(job, fresh=True))[:2] == (None, "read")
    assert preview_native(tmp_path/"absent", job)[0] is None and not (tmp_path/"absent").exists()
    with pytest.raises(ValueError, match="protected input"):
        verify_copy(original, direct/"input.dat", receipt+"wrong", producer="prepare", consumer="read", direct=True)

    def stage(work):
        new.inputs.stage_copy(original, work/"input.dat", expected=receipt)
        return _op().prepare(work)

    read = replace(_op(), prepare=stage, collect=lambda _: Files(("signal.dat",), ("input.dat",)))
    copied = new.submit(read)/"input.dat"
    assert verify_copy(original, copied, receipt, producer="prepare", consumer="read") == receipt
    both = new.submit(replace(read, key="both", collect=lambda _: Files(("input.dat",), ("input.dat",))))/"input.dat"
    from msdesign.store.retention import preview
    pure = preview(root, [copied.parent.name], remove=[copied])
    assert not pure.blockers and pure.working[0][:2] == (copied, original)
    assert preview(root, [both.parent.name], remove=[both]).blockers
    assert preview(root, [copied.parent.name], remove=[copied, original]).blockers
    from msdesign.store.index import decode
    assert "stamp" not in decode(attempt(root, both.parent.name)["copies"])["input.dat"]
    assert verify_copy(original, both, receipt, producer="prepare", consumer="read") == receipt
    other = new.submit(_op("prepare", "different"))/"signal.dat"
    other_id = new.inputs.identify(other)
    with pytest.raises(ValueError, match="(?i)copy"):
        verify_copy(other, copied, other_id, producer="prepare", consumer="read")
    def swapped(work):
        cmd = stage(work)
        (work/"input.dat").write_bytes(b"unrelated")
        return cmd
    with pytest.raises(ValueError, match="(?i)before publication"):
        new.submit(replace(read, key="swapped", prepare=swapped))
    adjusted = new.submit(replace(read, key="adjusted", prepare=swapped,
                                  collect=lambda _: Files(("input.dat",), ("input.dat",))))/"input.dat"
    assert adjusted.read_bytes() == b"unrelated"
    record, = inventory(root, [adjusted.parent.name])
    assert record.files[0].adjusted_from == receipt and record.files[0].receipt is None
    with pytest.raises(ValueError, match="(?i)copy"):
        verify_copy(original, adjusted, receipt, producer="prepare", consumer="read")
    removed = new.submit(replace(read, key="independent"))/"input.dat"
    if sys.platform == "win32":
        from msdesign.execution import maintenance as m, ownership
        monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coordination")
        release = m.preview_release(root, [removed.parent.name], [removed])
        m.release(release, lambda key: m.Approval("test", (key,), operation=release.id))
        assert new.submit(replace(read, key="independent")) == removed.parent
    else:
        removed.unlink()
    assert verify_copy(original, removed, receipt, producer="prepare", consumer="read") == receipt
    with pytest.raises(ValueError, match="(?i)copy"):
        verify_copy(other, removed, other_id, producer="prepare", consumer="read")
    record_result(root, "adopted", [("evidence", None, [copied])], basis="inspection/v1", sources=())
    adopted = preview(root, [copied.parent.name], remove=[copied])
    assert not adopted.working and adopted.blockers
    copied.write_bytes(b"edited")
    assert preview(root, [copied.parent.name], remove=[copied]).blockers
    with pytest.raises(ValueError, match="(?i)copy"):
        verify_copy(original, copied, receipt, producer="prepare", consumer="read")
    # Another process must not import scientific readers or hash the confirmed input.
    import subprocess
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from unittest.mock import patch
from msdesign.execution import Run
from msdesign.store.assets import bind_inputs
root, path, digest, original, receipt = sys.argv[1:]
with patch("msdesign.store.assets.fingerprint", side_effect=AssertionError):
    run = Run(root)
    bind_inputs(run.root, {path: digest})
    assert run.inputs.identify(path) == digest
    assert run.inputs.identify(original) == receipt
assert not any(n.startswith(("msdesign.store.codecs", "msdesign.tracing", "msdesign.adapters",
                             "msdesign.components", "msdesign.compute", "pyarrow")) for n in sys.modules)
""", str(root), str(a), expected[a], str(original), receipt], cwd=tmp_path, check=True)
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="(?i)frozen input"):
        new.inputs.identify(original)
    b.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="(?i)frozen input"):
        new.inputs.identify(b)


def test_only_registered_copies_are_visible_and_required_ones_stay_protected(tmp_path):
    from msdesign.store.retention import preview, cache_shortfall

    def prepare(work):
        for name in ("left", "right", "unlisted"):
            (work/name).write_bytes(b"fixture")
        return [sys.executable, "-c", "pass"]

    op = replace(_op(), prepare=prepare, collect=lambda _: Files(("left",), ("left", "right")))
    run = Run(tmp_path)
    work = run.submit(op)
    plan = preview(tmp_path, [work.name], remove=[work/"left", work/"right"])
    copies = plan.records[0].files
    def changed():
        raise ValueError("stale input")
    with pytest.raises(ValueError, match="stale input"):
        run.submit(replace(op, check_inputs=changed))
    assert [(f.path.name, f.product) for f in copies if f.copy] == [("left", True), ("right", False)]
    assert plan.blockers and cache_shortfall(80, 21, 100, 70) == 31
    (work/"right").unlink()
    assert run.submit(op) == work
    with pytest.raises(ValueError, match="(?i)filename"):
        run.submit(replace(op, key="invalid", collect=lambda _: Files(("../left",))))


@pytest.mark.parametrize("damage", ["empty","trajectory","status","field","replace","unbound","appeared"])
def test_summary_survives_but_broken_attempt_never_resumes(tmp_path,damage):
    from msdesign.store.assets import fingerprint
    run = Run(tmp_path, limits={"fly": 1, "solve": 0})
    path = run.submit(_op("fly"))
    ident = path.name
    field = tmp_path/"basis.pa"
    field.write_bytes(b"one")
    optional = tmp_path/"optional"
    bindings = {str(field):fingerprint(field), str(optional):None}
    def measure(stage,*args):
        assert stage!="second_prism"
        return dict(valid=True,accepted=True,attempt=ident if stage=="first_prism" else None,
                    mode="native", field=str(optional if damage=="unbound" else field),
                    dependencies={} if damage=="appeared" else bindings)
    p1 = operating_point({"model":"fixture"},root=run.root,measure=measure,stop_after="first_prism")
    if damage=="empty":
        (path/"signal.dat").write_bytes(b"")
    elif damage=="trajectory":
        (path/"signal.dat").unlink()
    elif damage=="replace":
        (path/"signal.dat").write_bytes(b"modified")
    elif damage=="field":
        field.write_bytes(b"two")
    elif damage=="status":
        with transaction(tmp_path) as db:
            db.execute("UPDATE attempts SET status='failed'")
    elif damage=="appeared":
        with transaction(tmp_path) as db:
            db.execute("UPDATE attempts SET evidence=?", (encode({"dependencies": bindings}),))
        existing = operating_point({"model":"fixture"},root=run.root,measure=measure,stop_after="first_prism")
        assert existing == p1
        optional.write_bytes(b"new")
    assert read_point(tmp_path,p1.ref)==p1
    with pytest.raises(ValueError,match=p1.parent):
        operating_point(root=tmp_path,resume=p1.ref,measure=measure,stop_after="second_prism")


@pytest.mark.skipif(sys.platform != "win32", reason="Local NTFS disposition")
def test_withdrawal_keeps_cost_and_binding_but_can_reuse_broader_observations(tmp_path, monkeypatch):
    import shutil
    from msdesign.execution import maintenance as m, ownership
    from msdesign.store.index import Candidate
    from msdesign.store.locations import DataRoot
    from msdesign.store.results import Reference, register_replica

    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coord")
    data = DataRoot.create(tmp_path/"data")
    other = DataRoot.create(tmp_path/"backup")
    root = data.new_study("run")
    run = Run(root, limits={"fly": 3, "solve": 0})
    exact = _op("fly", "fixed:short")
    who = Candidate("opt", {"v": 15})
    work = run.submit(exact, candidate=who)
    independent = run.submit(exact, fresh=True)
    wide = run.submit(replace(exact, key="fixed:wide"))
    ref = Reference(batch_id(root), work.name)
    source = work/"signal.dat"
    copy = other.path/ref.batch/source.relative_to(root)
    copy.parent.mkdir(parents=True)
    shutil.copyfile(source, copy)
    register_replica(root, ref, other)
    plan = m.preview_release(root, [ref], [source], action="quarantine", destination=data)
    m.quarantine(plan, lambda k: m.Approval("hold", (k,), operation=plan.id))
    plan.changes[-1].rename(source)
    with pytest.raises(FileNotFoundError):
        asset(root, work.name)
    with pytest.raises(FileNotFoundError):
        Run(root).inputs.identify(source)
    source.rename(plan.changes[-1])
    for candidate in (None, who):
        with pytest.raises(FileNotFoundError, match="withdrawn"):
            run.submit(exact, candidate=candidate)
    assert run.submit(replace(exact, coverage=("fixed", lambda path: path == wide))) == wide != independent
    with read_index(root) as db:
        assert tuple(db.execute("SELECT count(*),sum(charge) FROM attempts").fetchone()) == (3, 3)
    undo = m.preview_reinstate(root, plan.id)
    m.reinstate(undo, lambda k: m.Approval("undo", (k,), operation=undo.id))
    assert run.submit(exact, candidate=who) == work
