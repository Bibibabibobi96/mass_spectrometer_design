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
    run = Run(tmp_path)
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
