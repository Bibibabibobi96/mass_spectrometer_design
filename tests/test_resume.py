"""故障注入只启动普通 Python 子进程，不占真实批次。"""
import sys
import pytest
from msdesign.compute.multi_reflection_tof import operating_point, read_point
from msdesign.execution import Run
from msdesign.store.assets import asset
from msdesign.store.index import reserve, transaction


def test_window_and_rejection(tmp_path):
    run = Run(tmp_path)
    calls = []
    def measure(stage, inputs, parent, run):
        calls.append(stage)
        return dict(valid=True,accepted=True,qualified=None)
    with pytest.raises(ValueError):
        operating_point({"s":1},run=run,start_from="second_prism",measure=measure)
    assert not calls
    p1 = operating_point({"s":1},run=run,measure=measure,stop_after="first_prism")
    assert len(calls)==4
    with pytest.raises(ValueError):
        operating_point({"s":.6},run=run,resume=p1.ref,measure=measure)
    with pytest.raises(ValueError):
        operating_point(run=run,resume=p1.ref,measure=lambda *_:dict(valid=False,accepted=False))
    assert read_point(tmp_path,p1.ref)==p1
    window = dict(resume=p1.ref,start_from="second_prism",stop_after="second_prism")
    p2 = operating_point(run=run,measure=measure,**window)
    assert p2.parent==p1.ref and len(calls)==5
    assert operating_point(run=Run(tmp_path),**window)==p2
    with transaction(tmp_path) as db:
        db.execute("UPDATE points SET result='{}' WHERE ref=?",(p1.ref,))
    with pytest.raises(ValueError):
        read_point(tmp_path,p2.ref)


def test_native_recovery_and_exact_generation(tmp_path, monkeypatch):
    # 仅运行下方 print(42) 子进程，不占用真实求解器。
    monkeypatch.setattr("msdesign.execution.check_idle",lambda: None)
    run = Run(tmp_path, limits={"fly":1,"solve":3})
    def command(work):
        return [sys.executable,"-c","print(42)"]
    first = run.native("read","fixed",command)
    assert run.native("read","fixed",None)==first
    second = run.native("read","fixed",command,fresh=True)
    assert second!=first
    assert asset(tmp_path,first.name)==first
    first.rename(tmp_path/"missing")
    with pytest.raises(FileNotFoundError):
        asset(tmp_path,first.name)
    ident,_ = reserve(tmp_path,"fly","pending",False,None)
    with pytest.raises(RuntimeError):
        reserve(tmp_path,"solve","other",False,None)
    run.reconcile(ident,started=False,evidence="fixture: stopped before launch")
    with transaction(tmp_path) as db:
        assert db.execute("SELECT sum(charge) FROM attempts").fetchone()[0]==0
    for i in range(3):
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
    monkeypatch.setattr("msdesign.execution.check_idle",lambda: None)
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
