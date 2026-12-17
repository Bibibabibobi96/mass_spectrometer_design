"""故障注入只启动普通 Python 子进程，不占真实批次。"""
from dataclasses import replace
from functools import partial
import sqlite3
import sys
import pytest
from msdesign.compute.multi_reflection_tof import operating_point, read_point
from msdesign.execution import Run
from msdesign.execution.native import _admit
from msdesign.native.operation import Evidence, Files, Operation
from msdesign.store.assets import asset
from msdesign.store.index import attempt, read_index, reserve, transaction


def test_window_and_rejection(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        read_point(tmp_path, "missing")
    assert not (tmp_path / "index.sqlite").exists()
    run = Run(tmp_path)
    calls = []
    def measure(stage, inputs, parent, run):
        calls.append(stage)
        return dict(valid=True,accepted=True,qualified=None)
    with pytest.raises(ValueError):
        operating_point({"s":1},run=run,start_from="second_prism",measure=measure)
    assert not calls
    def mutate(stage, inputs, parent, run):
        inputs["grid"]["pitch"][0] = 8.
    config = {"grid": {"pitch": [1.]}}
    with pytest.raises(TypeError):
        operating_point(config, run=run, measure=mutate, stop_after="oa_focus")
    result = dict(valid=True, accepted=True, fit={"volts": [20.]})
    point = operating_point(config, run=run, measure=lambda *_: result, stop_after="oa_focus")
    config["grid"]["pitch"][0] = 3.
    result["fit"]["volts"].clear()
    assert point == read_point(tmp_path, point.ref)
    assert point.inputs["grid"]["pitch"] == (1.,) and point.result["fit"]["volts"] == (20.,)
    with pytest.raises(TypeError):
        point.result["fit"]["volts"] = (0.,)
    p1 = operating_point({"s":1},run=run,measure=measure,stop_after="first_prism")
    assert len(calls)==4
    with pytest.raises(ValueError):
        operating_point({"s":.6},run=run,resume=p1.ref,measure=measure)
    with pytest.raises(ValueError):
        operating_point(run=run,resume=p1.ref,measure=lambda *_:dict(valid=False,accepted=False))
    with transaction(tmp_path):
        # A concurrent writer reservation must not prevent this read.
        assert read_point(tmp_path,p1.ref)==p1
    window = dict(resume=p1.ref,start_from="second_prism",stop_after="second_prism")
    p2 = operating_point(run=run,measure=measure,**window)
    assert p2.parent==p1.ref and len(calls)==5
    assert operating_point(run=Run(tmp_path),**window)==p2
    with transaction(tmp_path) as db:
        db.execute("UPDATE points SET result='{}' WHERE ref=?",(p1.ref,))
    with pytest.raises(ValueError):
        read_point(tmp_path,p2.ref)


def test_direct_dependencies_reuse_prefix_and_resolve_only_requested_stages(tmp_path):
    run = Run(tmp_path)
    resolved, measured = [], []

    def stage_inputs(stage, config, run):
        resolved.append(stage)
        return {"voltage": config[stage]}

    def measure(stage, inputs, parent, run):
        measured.append(stage)
        return dict(valid=True,accepted=True)

    options = dict(run=run,stage_inputs=stage_inputs,measure=measure)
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
    from research.compact_mr import run as mr
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion
    from msdesign.store import read_observations

    source = ParticleRelease(ion(524,1),[11,22,33],[1,1,1],[0,0,0],
                             [[0,0,z] for z in (.9,1,1.1)],[[0,0,-1]]*3)
    from msdesign.tracing.motion import SampledTrack
    from msdesign.tracing.terminal import StopReason, TrackEnd

    tracks = mr.simion.FlightTracks(tmp_path/"stripe", source, tuple(
        SampledTrack([0., 2.], [position, [0., 0., -.1]], source.velocity_m_s[:2],
                     TrackEnd(pid, StopReason.CONTACT, complete=True, stop_s=2.))
        for pid, position in zip(source.particle_id, source.position_m, strict=True)))
    stripe = SimpleNamespace(result={"attempt":"stripe","field":"published.pa","target_k":1.})
    (tmp_path/"stripe").mkdir()
    monkeypatch.setattr(mr,"release",lambda *_: source)
    monkeypatch.setattr(mr,"asset",lambda *_args,**_kwargs: tmp_path/"stripe")
    axes = [0]
    problem = mr.problem(tmp_path, 1., tuning={"active_axes": axes})
    axes.append(1)
    assert problem["tuning"]["active_axes"] == (0,)
    with pytest.raises(ValueError):
        mr.problem(tmp_path, 1., prism_voltages_v=(True, 1.))
    with pytest.raises(ValueError, match="controls"):
        mr.problem(tmp_path, 1., tuning={"active_axes": [1, 1]})
    checked = []
    identify = mr.input_reader(lambda path: checked.append(path) or "fixture")
    external = tmp_path / "input.txt"
    external.write_text("first")
    assert identify(external) == identify(external) == "fixture" and len(checked) == 1
    external.write_text("changed")
    with pytest.raises(ValueError, match="已变更"):
        identify(external)
    (tmp_path/"run-0855").mkdir()
    (tmp_path/"run-0855/oa_focus.json").write_text('{"reference_particle_id": 22}')
    inputs = mr.stage_inputs("first_prism", problem, SimpleNamespace(), identify=lambda _: "test")
    assert inputs["reference_id"] == 22
    assert inputs["extraction_method"] == mr.simion.EXTRACTION_METHOD
    legacy = dict(inputs, native={}, request={})
    del legacy["extraction_method"]
    assert not mr.check_archived_inputs(SimpleNamespace(inputs=legacy), inputs)

    def forbidden(*args, **kwargs):
        raise AssertionError("detector attempted native flight or reread tracks")

    monkeypatch.setattr(mr,"trace",forbidden)
    monkeypatch.setattr(mr.simion,"read_trajectories",forbidden)
    with pytest.raises(ValueError):
        mr.measure("first_prism", dict(inputs, reference_id=77), stripe, Run(tmp_path))
    plane = mr.ObservationPlane.axial("detector", 0., "mr_entry", half_widths_m=(1.,1.))
    config = dict(base=str(tmp_path), scale=1., detector_plane=asdict(plane),
                  detector_offset_m=.1, birth_axis=(0.,0.,1.))
    result = mr.measure("detector_measurement",config,stripe,Run(tmp_path),recent={"stripe":tracks})
    assert result["attempt"] == "stripe"
    assert len(result["tof_s"]) == 3
    assert len(list((tmp_path/"observations").iterdir())) == 1
    # Cached arrivals must not be combined with collision evidence from another flight.
    # A cold read obtains the contact state from the matched observation alone.
    assert mr.measure("detector_measurement", config, stripe, Run(tmp_path)) == result
    mixed = replace(tracks, work=tmp_path/"other")
    with pytest.raises(ValueError, match="试次"):
        mr.measure("detector_measurement",config,stripe,Run(tmp_path),recent={"stripe":mixed})
    raw = read_observations(next((tmp_path/"observations").iterdir()))[1]
    arrivals = raw.select(plane=plane, direction=-1)
    end = arrivals.ends[0]
    for wrong in (replace(end, reason=StopReason.DOMAIN_EXIT), replace(end, stop_s=None),
                  replace(end, last=replace(end.last, position_m=(0., 0., -.2))),
                  replace(end, last=replace(end.last, position_m=(2., 0., -.1)))):
        with pytest.raises(ValueError, match="终态"):
            mr.detector.detector_focus(replace(arrivals, ends=(wrong, *arrivals.ends[1:])), offset_m=.1,
                                       reference_ids=source.particle_id, birth_axis=config["birth_axis"])


def _op(kind="read", key="fixed"):
    meter = kind if kind in ("fly", "solve") else None
    def observe(work, code):
        if not meter:
            return Evidence(code == 0)
        return Evidence(code == 0, meter, 1 if code == 0 else None)

    return Operation(method="fixture.v1", kind=kind, key=key, exclusive=(),
                     prepare=lambda _: [sys.executable, "-c", "open('signal.dat','wb').write(b'value')"],
                     observe=observe,
                     collect=lambda _: Files(("signal.dat",)))


def _reserve(root, op):
    return reserve(root, op.method, op.kind, op.key, None, fresh=False, admit=_admit)[0]


def test_native_recovery_and_exact_generation(tmp_path, monkeypatch):
    run = Run(tmp_path, limits={"fly": 1, "solve": 1})
    op = _op()
    first = run.native(op)
    assert run.native(op) == first
    assert run.native(op, fresh=True) != first
    assert run.native(replace(op, method="another.v1")) != first
    assert Run(tmp_path).native(op) == asset(tmp_path, first.name) == first
    (first/"signal.dat").write_bytes(b"changed")
    with pytest.raises(ValueError, match="已变更"):
        run.native(op)
    pending = _op("fly")
    ident = _reserve(tmp_path, pending)
    with pytest.raises(RuntimeError, match="在途"):
        run.native(_op("solve"))
    with pytest.raises(ValueError, match="不匹配"):
        run.reconcile(ident, op, started=False, evidence="wrong method")
    run.reconcile(ident, pending, started=False, evidence="stopped before launch")
    assert attempt(tmp_path, ident)["charge"] == 0
    with pytest.raises(RuntimeError, match="失败试次"):
        run.native(pending)
    pending = replace(pending, key="another")
    broken = replace(_op("solve"), collect=lambda _: Files(("absent",)))
    with pytest.raises(FileNotFoundError):
        run.native(broken)
    with read_index(tmp_path) as db:
        assert tuple(db.execute("SELECT completed,starts,charge,status FROM attempts WHERE kind='solve'").fetchone()) == (1, 1, 1, "failed")
    with pytest.raises(RuntimeError, match="失败试次"):
        run.native(broken)
    with pytest.raises(RuntimeError, match="额度"):
        run.native(_op("solve", "other"))
    with monkeypatch.context() as m:
        m.setattr("msdesign.execution.native.publish", lambda *_: sys.exit(1))
        with pytest.raises(SystemExit):
            run.native(pending)
    with read_index(tmp_path) as db:
        ident, = db.execute("SELECT id FROM attempts WHERE status='finished'").fetchone()
    work = tmp_path / ("tmp-"+ident)
    published = tmp_path / work.name[4:]
    work.rename(published)
    assert Run(tmp_path).native(pending) == published


def test_reconcile_requires_matching_request_and_keeps_completion_evidence(tmp_path):
    from msdesign.adapters.comsol.batch import _observe as _observe_solve
    from msdesign.store.index import update_attempt

    run = Run(tmp_path, limits={"fly": 0, "solve": 1})
    op = replace(_op("solve"), observe=partial(_observe_solve, operation="plate-solve"))
    ident = _reserve(tmp_path, op)
    update_attempt(tmp_path, ident, "reserved", "running")
    work = tmp_path/("tmp-"+ident)
    work.mkdir()
    (work/"signal.dat").write_bytes(b"value")
    log = work/"process.log"
    log.write_bytes(b"MSDESIGN_COMSOL_SOLVE_START\n")
    with pytest.raises(ValueError, match="完成依据"):
        run.reconcile(ident, op, started=True, evidence="partial", complete=True)
    log.write_bytes(log.read_bytes()+b"MSDESIGN_COMSOL_COMPLETE\n")
    path = run.reconcile(ident, op, started=True, evidence="process stopped", complete=True)
    assert run.native(op) == path
    assert attempt(tmp_path, ident)["charge"] == 1


def test_recovery_never_signs_a_substituted_result(tmp_path, monkeypatch):
    run = Run(tmp_path)
    with monkeypatch.context() as m:
        m.setattr("msdesign.execution.native.publish", lambda *_: sys.exit(1))
        with pytest.raises(SystemExit):
            run.native(_op())
    work, = tmp_path.glob("tmp-*")
    (work/"signal.dat").write_bytes(b"substituted")
    with pytest.raises(ValueError, match="已变更"):
        run.native(_op())
    assert attempt(tmp_path, work.name[4:])["status"] == "failed"
    with pytest.raises(RuntimeError, match="失败试次"):
        run.native(_op())


@pytest.mark.parametrize("kind,n", [("read", 1), ("solve", 2), ("solve", 0)])
def test_wrong_number_of_starts_is_quarantined(tmp_path, kind, n):
    from msdesign.adapters.comsol.batch import _observe
    run = Run(tmp_path, limits={"fly": 0, "solve": max(1, n)})
    markers = "MSDESIGN_COMSOL_SOLVE_START\nMSDESIGN_COMSOL_COMPLETE\n"*n
    op = replace(_op(kind), prepare=lambda _: [sys.executable, "-c", f"print({markers!r})"],
                 observe=partial(_observe, operation="plate-"+kind))
    with pytest.raises(RuntimeError, match="unknown"):
        run.native(op)
    with read_index(tmp_path) as db:
        row = db.execute("SELECT * FROM attempts").fetchone()
    assert (row["status"], row["charged_kind"], row["starts"], row["charge"]) == ("unknown", "solve", n or None, max(n, 1))
    with pytest.raises(ValueError):
        run.reconcile(row["id"], op, started=True, evidence="conflicting markers", complete=True)
    if n:
        with pytest.raises(ValueError):
            run.reconcile(row["id"], op, started=False, evidence="ignore launches")
    with pytest.raises(RuntimeError, match="待核"):
        run.native(_op("solve", "other"))
    run.reconcile(row["id"], op, started=True, evidence="confirmed failed")
    with pytest.raises(RuntimeError, match="额度"):
        run.native(_op("solve", "other"))


def test_no_implicit_new_budget(tmp_path):
    with pytest.raises(PermissionError):
        Run(tmp_path).native(_op("fly"))
    Run(tmp_path, limits={"fly": 1, "solve": 0})
    with pytest.raises(ValueError):
        Run(tmp_path, limits={"fly": 2, "solve": 0})
    run = Run(tmp_path/"explicit", limits={"fly": None, "solve": 0})
    with pytest.raises(RuntimeError, match="额度"):
        run.native(_op("solve"))
    work = run.native(_op("fly"))
    assert attempt(run.root, work.name)["charge"] == 1


def test_frozen_inputs_bind_together_and_reuse_without_reads(tmp_path, monkeypatch):
    from msdesign.store.assets import fingerprint
    root = tmp_path/"run"
    a, b = tmp_path/"a", tmp_path/"b"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    expected = {p: fingerprint(p) for p in (a, b)}
    run = Run(root)
    with pytest.raises(ValueError):
        run.inputs.bind({a: expected[a], b: "wrong"})
    with read_index(root) as db:
        assert not db.execute("SELECT * FROM frozen_inputs").fetchall()
    run.inputs.bind(expected)
    monkeypatch.setattr("msdesign.store.assets.fingerprint", lambda *_: pytest.fail("unexpected hash"))
    new = Run(root)
    new.inputs.bind(expected)
    assert new.inputs.identify(a) == expected[a]
    from msdesign.store.assets import stage_copy
    monkeypatch.setattr("msdesign.store.assets.sha256", lambda: pytest.fail("unnecessary copy hash"))
    stage_copy(a, tmp_path/"copy", inputs=new.inputs, expected=expected[a])
    assert (tmp_path/"copy").read_bytes() == a.read_bytes()
    b.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="冻结输入"):
        new.inputs.identify(b)


def test_only_registered_copies_are_visible_and_required_ones_stay_protected(tmp_path):
    from msdesign.store.assets import preview_copies

    def prepare(work):
        for name in ("left", "right", "unlisted"):
            (work/name).write_bytes(b"fixture")
        return [sys.executable, "-c", "pass"]

    op = replace(_op(), prepare=prepare, collect=lambda _: Files(("left",), ("left", "right")))
    run = Run(tmp_path)
    work = run.native(op)
    copies = preview_copies(tmp_path, [work.name])["copies"]
    assert [name for name, *_ in copies] == [str(work/"left"), str(work/"right")]
    assert "保护" in copies[0][2] and "工作副本" in copies[1][2]
    (work/"right").unlink()
    assert run.native(op) == work
    with pytest.raises(ValueError, match="文件名"):
        run.native(replace(op, key="invalid", collect=lambda _: Files(("../left",))))


@pytest.mark.parametrize("damage", ["empty","trajectory","status","field","replace"])
def test_summary_survives_but_broken_attempt_never_resumes(tmp_path,damage):
    from msdesign.store.assets import fingerprint
    run = Run(tmp_path, limits={"fly": 1, "solve": 0})
    path = run.native(_op("fly"))
    ident = path.name
    field = tmp_path/"basis.pa"
    field.write_bytes(b"one")
    def measure(stage,*args):
        assert stage!="second_prism"
        return dict(valid=True,accepted=True,attempt=ident if stage=="first_prism" else None,
                    dependencies={str(field):fingerprint(field)})
    p1 = operating_point({"model":"fixture"},run=run,measure=measure,stop_after="first_prism")
    if damage=="empty":
        (path/"signal.dat").write_bytes(b"")
    elif damage=="trajectory":
        (path/"signal.dat").unlink()
    elif damage=="replace":
        (path/"signal.dat").write_bytes(b"modified")
    elif damage=="field":
        field.write_bytes(b"two")
    else:
        with transaction(tmp_path) as db:
            db.execute("UPDATE attempts SET status='failed'")
    assert read_point(tmp_path,p1.ref)==p1
    with pytest.raises(ValueError,match=p1.parent):
        operating_point(run=Run(tmp_path),resume=p1.ref,measure=measure,stop_after="second_prism")
