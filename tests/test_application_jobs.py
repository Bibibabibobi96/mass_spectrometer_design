"""Reference controller and selective report reads on a fresh workspace."""

import json

import h5py
import numpy as np
import pytest

from msdesign.application import jobs, projects, simulation
from msdesign.application.conditions import Source, Study
from msdesign.application.studies import Search
from msdesign.execution import ownership
from msdesign.store.codecs.report import read_report, write_report


def test_stop_and_resume_reference_sweep(tmp_path, monkeypatch):
    pending, calls = [], []
    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coordination")
    monkeypatch.setattr(jobs.background, "launch", pending.append)
    root = tmp_path/"workspace"
    pid = 2**53 + 1
    source = Source(shape="table", rows=((pid, 1., 0., 0., 0., 0., 0., 0., 1000.),))
    study = Study(source=source, duration_s=3e-6, max_step_s=1e-7, samples=13)
    sweep = Search(parameter="electric_v_m[0]", values=(0., 1., 0.))
    record = projects.project(None, {"Test": projects.condition(None, study, sweep)}, "Test")
    review = jobs.review(root, record, {})
    folder, submitted = jobs.start(root, record, {}, reviewed=review)
    with pytest.raises(ValueError, match="Review the submission again"):
        jobs.start(root, record, {}, reviewed=review)
    assert submitted and jobs.start(root, record, {}) == (folder, False)
    other = projects.project(None, {"Single": projects.condition(None, study)}, "Single")
    with pytest.raises(ValueError, match="still active"):
        jobs.start(root, other, {})
    assert jobs.folders(root) == [folder]
    run = simulation.run

    def stop_after_first(model, drives, conditions, **options):
        calls.append(conditions.electric_v_m[0])
        result = run(model, drives, conditions, **options)
        if len(calls) == 1:
            jobs.stop(folder)
        return result

    monkeypatch.setattr(simulation, "run", stop_after_first)
    jobs.work(pending.pop())
    assert jobs.status(folder)["state"] == "stopped" and calls == [0.]
    with pytest.raises(ValueError, match="completed"):
        jobs.result(folder)
    assert jobs.start(root, jobs.snapshot(folder), {}, resume=True) == (folder, True)
    jobs.work(pending.pop())
    assert jobs.status(folder)["state"] == "completed" and calls == [0., 1.]
    assert projects.matches(jobs.snapshot(folder), record)
    keys = ("hit_id", "hit_time_s", "end_status", "candidates")
    result = jobs.result(folder, only=keys)
    assert set(result) == set(keys) and result["hit_id"].tolist() == [pid]
    assert result["hit_time_s"] == pytest.approx([2e-6])
    assert isinstance(result["end_status"][0], str)
    assert result["candidates"][2]["reused_from"] == 0
    assert jobs.start(root, record, {}) == (folder, False) and not pending
    from msdesign.execution.space import Growth, Space
    with Space().writing(root/"new", Growth("new", None, "unknown"), allowance=1024):
        with pytest.raises(ValueError, match="exclusive"):
            jobs.start(root, other, {})
        assert jobs.start(root, record, {}) == (folder, False)


def test_report_skips_text_columns_and_reads_inline_status(tmp_path, monkeypatch):
    path = tmp_path/"columns.h5"
    text = np.array([["valid", "", "β"]])
    write_report(path, dict(metrics={"hits": 3}, status=text))
    np.testing.assert_array_equal(read_report(path)["status"], text)
    with h5py.File(path) as data:
        assert "$array" in json.loads(data["report"][()])["status"]
    legacy = tmp_path/"inline.h5"
    with h5py.File(legacy, "x") as data:
        data.attrs["format"] = "msdesign-report/1"
        data.create_dataset("report", data=b'{"status":["valid"]}')
    assert read_report(legacy)["status"] == ["valid"]
    reads = []
    get = h5py.Dataset.__getitem__

    def observe(dataset, key):
        reads.append(dataset.name)
        return get(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", observe)
    assert read_report(path, only=("metrics",)) == {"metrics": {"hits": 3}}
    assert reads == ["/report"]
