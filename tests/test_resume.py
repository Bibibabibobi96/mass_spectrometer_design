"""故障注入只启动普通 Python 子进程，不占真实批次。"""
import sqlite3
import sys
import pytest
from msdesign.compute.multi_reflection_tof import operating_point, read_point
from msdesign.execution import Run
from msdesign.store.assets import asset
from msdesign.store.index import reserve, transaction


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
    inputs = mr.stage_inputs("first_prism", problem, SimpleNamespace(simion=None), identify=lambda _: "test")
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


def test_native_recovery_and_exact_generation(tmp_path, monkeypatch):
    # 仅用 Python 子进程打印模拟标记，不占用真实求解器。
    monkeypatch.setattr("msdesign.execution.native.check_idle", lambda: None)
    run = Run(tmp_path, limits={"fly":1,"solve":3})
    def command(work):
        return [sys.executable,"-c","print(42)"]
    first = run.native("read","fixed",command)
    assert run.native("read","fixed",None)==first
    second = run.native("read","fixed",command,fresh=True)
    assert second!=first
    assert Run(tmp_path).native("read", "fixed", None) == first
    assert asset(tmp_path,first.name)==first
    first.rename(tmp_path/"missing")
    with pytest.raises(FileNotFoundError):
        run.native("read", "fixed", None)
    with pytest.raises(FileNotFoundError):
        asset(tmp_path,first.name)
    ident,_ = reserve(tmp_path,"fly","pending",False,None)
    with pytest.raises(RuntimeError):
        reserve(tmp_path,"solve","other",False,None)
    run.reconcile(ident,started=False,evidence="fixture: stopped before launch")
    with transaction(tmp_path) as db:
        assert db.execute("SELECT sum(charge) FROM attempts").fetchone()[0]==0
    # A rejected workbench load is distinguishable from a missing Fly receipt.
    from msdesign.execution.native import _outcome
    loading = tmp_path/"loading"
    loading.mkdir()
    (loading/"process.log").write_bytes(b"lua: IOB file loading failed: bad program\n")
    assert _outcome(loading, "fly", 1) == ("failed", 0)
    (loading/"fly_started").write_bytes(b"started\n")
    assert _outcome(loading, "fly", 1) == ("failed", 1)

    def empty_solve(work):
        (work/"plate.mph").touch()
        return [sys.executable, "-c", "print('MSDESIGN_COMSOL_SOLVE_START'); print('MSDESIGN_COMSOL_COMPLETE')"]
    with pytest.raises(ValueError, match="plate.mph"):
        run.native("solve", "empty", empty_solve)
    with pytest.raises(RuntimeError, match="失败试次"):
        run.native("solve", "empty", None)
    for i in range(2):
        ident,_ = reserve(tmp_path,"solve",str(i),False,None)
        run.reconcile(ident,started=True,evidence="fixture: failed after start")
    with pytest.raises(RuntimeError):
        reserve(tmp_path,"solve","fourth",False,None)
    ident,_ = reserve(tmp_path,"read","interrupted",False,None)
    (tmp_path/ident).mkdir()
    with transaction(tmp_path) as db:
        db.execute("UPDATE attempts SET status='finished' WHERE id=?",(ident,))
    assert run.native("read","interrupted",None)==tmp_path/ident
    assert run.native("read","interrupted",None).name==ident

@pytest.mark.parametrize("kind,n", [("read",1),("solve",2)])
def test_wrong_number_of_starts_is_quarantined(tmp_path, monkeypatch, kind, n):
    monkeypatch.setattr("msdesign.execution.native.check_idle", lambda: None)
    run = Run(tmp_path,limits={"fly":0,"solve":3})
    markers = "MSDESIGN_COMSOL_SOLVE_START\nMSDESIGN_COMSOL_COMPLETE\n"*n
    command = lambda _: [sys.executable,"-c",f"print({markers!r})"]
    with pytest.raises(RuntimeError,match="unknown"):
        run.native(kind,"bad",command)
    with transaction(tmp_path) as db:
        ident,status,cost = db.execute("SELECT id,status,charge FROM attempts").fetchone()
    assert (status,cost)==("unknown",n)
    for started in (True,False):
        with pytest.raises(ValueError):
            run.reconcile(ident,started=started,evidence="conflicting markers",complete=started)
    with pytest.raises(RuntimeError):
        run.native("solve","other",command)


def test_no_implicit_new_budget(tmp_path):
    Run(tmp_path)
    with pytest.raises(PermissionError):
        reserve(tmp_path,"fly","new",False,None)
    Run(tmp_path,limits={"fly":1,"solve":0})
    with pytest.raises(ValueError):
        Run(tmp_path,limits={"fly":2,"solve":0})
    other = tmp_path/"explicit"
    Run(other, limits={"fly":None, "solve":0})
    with pytest.raises(RuntimeError, match="额度"):
        reserve(other, "solve", "denied", False, None)
    ident, _ = reserve(other, "fly", "allowed", False, None)
    from msdesign.store.index import read_index
    with read_index(other) as db:
        assert db.execute("SELECT charge FROM attempts WHERE id=?", (ident,)).fetchone()[0] == 1


@pytest.mark.parametrize("damage", ["marker","trajectory","status","field","replace"])
def test_summary_survives_but_broken_attempt_never_resumes(tmp_path,damage):
    from msdesign.store.assets import fingerprint, publish
    run = Run(tmp_path,limits={"fly":1,"solve":0})
    ident,_ = reserve(tmp_path,"fly","case",False,None)
    w = tmp_path/("tmp-"+ident)
    w.mkdir()
    (w/"fly_started").write_bytes(b"started\n")
    (w/"fly_completed").write_bytes(b"completed\n")
    (w/"trajectory.csv").write_bytes(b"original")
    with transaction(tmp_path) as db:
        db.execute("UPDATE attempts SET status='finished'")
    path = publish(tmp_path,ident)
    field = tmp_path/"basis.pa"
    field.write_bytes(b"one")
    def measure(stage,*args):
        assert stage!="second_prism"
        return dict(valid=True,accepted=True,attempt=ident if stage=="first_prism" else None,
                    dependencies={str(field):fingerprint(field)})
    p1 = operating_point({"model":"fixture"},run=run,measure=measure,stop_after="first_prism")
    if damage=="marker":
        (path/"fly_completed").write_bytes(b"")
    elif damage=="trajectory":
        (path/"trajectory.csv").unlink()
    elif damage=="replace":
        (path/"trajectory.csv").write_bytes(b"modified")
    elif damage=="field":
        field.write_bytes(b"two")
    else:
        with transaction(tmp_path) as db:
            db.execute("UPDATE attempts SET status='failed'")
    assert read_point(tmp_path,p1.ref)==p1
    with pytest.raises(ValueError,match=p1.parent):
        operating_point(run=Run(tmp_path),resume=p1.ref,measure=measure,stop_after="second_prism")
