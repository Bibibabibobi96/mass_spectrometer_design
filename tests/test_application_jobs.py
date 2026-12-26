"""Reference controller and selective report reads on a fresh workspace."""

from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from msdesign.application import diagnostics, jobs, projects, simulation
from msdesign.application.conditions import Source, Study, axial_example
from msdesign.application.examples import plates
from msdesign.application.signals import Detector
from msdesign.application.studies import Search
from msdesign.execution import ownership
from msdesign.fields.drive import StaticDrive
from msdesign.store.codecs.report import read_report, write_report


def test_voltage_job_keeps_the_first_snapshot_and_actual_wiring(tmp_path, monkeypatch):
    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coordination")
    monkeypatch.setattr(jobs.background, "launch", jobs.work)
    design, drives, flight = plates()
    root = tmp_path/"workspace"

    def project(study, table=drives):
        return projects.project(design, {"Bias": projects.condition(table, study)}, "Bias")

    check = Study(action="voltages")
    original = project(replace(flight, backend="reference", action="voltages", duration_s=check.duration_s,
                               samples=check.samples, magnet=({"kind": "map", "path": str(tmp_path/"unused.h5")},)))
    folder, submitted = jobs.start(root, original, {})
    assert submitted and jobs.start(root, project(check), {}) == (folder, False)
    assert projects.matches(jobs.snapshot(folder), original)
    direct = simulation.run(design, drives, check)
    np.testing.assert_array_equal(jobs.result(folder)["voltages_v"], direct["voltages_v"])
    adjusted = drives.updated({("stage/rear", "trim"): StaticDrive(11.)})
    assert jobs.review(root, project(check, adjusted), {})[1] is None
    for changes in (dict(time_s=1e-9), dict(duration_s=2e-6), dict(samples=5)):
        assert jobs.review(root, project(replace(check, **changes)), {})[1] is None


def test_field_motion_and_readout_keep_their_own_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coordination")
    monkeypatch.setattr(jobs.background, "launch", jobs.work)
    design, drives, study = axial_example()
    root = tmp_path/"workspace"

    def project(**changes):
        return projects.project(design, {"Plate": projects.condition(drives, replace(study, **changes))}, "Plate")

    def info(**changes):
        return jobs.preview(project(**changes), {})

    field = info(action="field")
    assert info(action="field", source=Source(seed=5), analysis={"mode": "counts"}, samples=3) == field
    assert info(action="field", points_m=((0., 0., .003),)) != field
    assert info(action="field", time_s=1e-9) != field
    gas = replace(study.gas, kind="uniform")
    changed = replace(gas, seed=15, sample_group="second", cross_section_m2=2.e-18)
    bath = info(action="field", gas=gas)
    assert info(action="field", source=Source(shape="table"), gas=changed) == bath
    assert info(action="field", gas=replace(gas, pressure_pa=2.)) != bath
    assert info(gas=changed)["motion_key"] != info(gas=gas)["motion_key"]
    assert info(points_m=(), time_s=1e-9) == info(points_m=())
    folder, _ = jobs.start(root, project(), {})
    trial = jobs.status(folder)
    assert info(replay=Study().replay, electric_map={"path": "unused.h5"})["key"] == trial["key"]
    assert info(action="replay")["key"] != trial["key"]
    for changes in (dict(points_m=((0., 0., .003),)), dict(time_s=1e-9), dict(samples=21), dict(source=Source(seed=5))):
        assert jobs.review(root, project(**changes), {})[1] is None
    readout, prior = jobs.review(root, project(analysis={"mode": "counts"}), {})
    assert readout["key"] != trial["key"] and prior == folder
    assert readout["motion_key"] == trial["motion_key"]
    saved = jobs.result(prior)
    replayed = diagnostics.from_crossings(saved, Detector(mode="counts"))
    np.testing.assert_array_equal(replayed["incident_id"], saved["event_id"])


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

    # A concurrent stop cannot turn an interrupted evaluation into a completed checkpoint.
    single, _ = jobs.start(root, other, {})

    def interrupt(*args, **kwargs):
        jobs.stop(single)
        raise InterruptedError

    monkeypatch.setattr(simulation, "run", interrupt)
    with pytest.raises(InterruptedError):
        jobs.work(pending.pop())
    assert jobs.status(single)["state"] == "unconfirmed"
    with pytest.raises(ValueError, match="clean stop"):
        jobs.start(root, other, {}, resume=True)


def test_queued_probe_resume_keeps_original_magnetic_solution(tmp_path, monkeypatch):
    from msdesign.application import native

    monkeypatch.setattr(ownership, "_directory", lambda: tmp_path/"coordination")
    monkeypatch.setattr(jobs.background, "launch", lambda folder: None)
    monkeypatch.setattr(native, "native_files", lambda *args: ())
    monkeypatch.setattr(native, "native_session", lambda *args, **kwargs: lambda *args: {})
    root = tmp_path/"workspace"
    coil = dict(kind="winding", r_m=(.001, .002), z_m=(-.001, .001), current_a=1., turns=10)

    def project(z):
        study = Study(backend="comsol", action="magnetostatic", magnet=(coil,), points_m=((0., 0., z),))
        return projects.project(None, {"coil": projects.condition(None, study)}, "coil")

    owner, _ = jobs.start(root, project(0.), dict(solve_limit=1, exploration_mib=1))
    jobs.work(owner)
    probes = project(.003)
    folder, _ = jobs.start(root, probes, {})
    jobs.stop(folder)
    jobs.work(folder)
    assert jobs.status(folder)["state"] == "stopped"
    assert jobs.start(root, probes, {}, resume=True) == (folder, True)
    assert jobs.status(folder)["solution_job"] == owner.name
    jobs.stop(folder)
    jobs.work(folder)
    receipt = jobs.status(folder)
    del receipt["solution_job"]
    jobs.write_parameters(folder/"status.json", receipt)
    with pytest.raises(ValueError, match="COMSOL solves"):
        jobs.start(root, probes, {}, resume=True)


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
