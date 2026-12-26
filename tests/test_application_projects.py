"""Portable inputs and detached reports retain different scopes."""
from dataclasses import replace

import numpy as np
import pytest

from msdesign.application import jobs, projects, simulation
from msdesign.application.conditions import Source, Study, axial_example
from msdesign.application.magnetics import save_magnetic_map
from msdesign.application.studies import Search
from msdesign.fields.response import GridDomain
from msdesign.model_io import Contents, pin, save_package
from msdesign.store.codecs.grids import write_grid
from msdesign.store.codecs.parameters import read_parameters


def test_revisions_and_shared_maps_move_together(tmp_path):
    axes = (np.array([-.01, .01]),)*3
    grid = GridDomain("Electric", axes, fixed_v_m=np.ones((2, 2, 2, 3)))
    write_grid(tmp_path/"e.h5", grid, frame="lab", basis="E")
    magnet = save_magnetic_map(tmp_path/"b.h5", [dict(kind="uniform", magnetic_t=(0., 0., .12))],
                               ((-.01,)*3, (.01,)*3), (2,)*3)
    design, drives, study = axial_example()
    study = replace(study, electric="map", electric_map=dict(path=str(tmp_path/"e.h5"), frame="lab", basis="E"),
                    magnet=(magnet,), action="field")
    item = projects.condition(drives, study, Search())
    record = projects.project(design, {"A": item, "B": item}, "A")
    record = projects.remember(record, "Initial")
    record["active"] = "B"
    with pytest.raises(ValueError):
        projects.remember(record, "Initial")
    record["local"] = {"executable": "private.exe"}
    package = tmp_path/"share.msproj.zip"
    projects.save_bundle(package, record, names=["B"], include_search=False, include_revisions=True)
    assert str(tmp_path/"e.h5") == item["study"]["electric_map"]["path"]
    files, _ = projects.open_bundle(package, tmp_path/"delivery")
    raw = read_parameters(files["study.msproj.json"])
    assert set(raw["conditions"]) == {"B"} and "local" not in raw
    assert len(list((tmp_path/"delivery/maps").iterdir())) == 2
    assert raw["conditions"]["B"]["study"]["electric_map"]["path"] == "maps/1.h5"
    (tmp_path/"delivery").rename(tmp_path/"elsewhere")
    data = projects.open_project(tmp_path/"elsewhere/study.msproj.json")
    projects.save_project(tmp_path/"elsewhere/revised.msproj.json", data)
    assert read_parameters(tmp_path/"elsewhere/revised.msproj.json") == raw
    earlier = projects.recall(data, "Initial")
    assert earlier["active"] == "A" and "revisions" not in earlier["revisions"]["Initial"]
    for value in data, earlier:
        d, v, s, search = projects.inputs(value)
        assert search is None and str(tmp_path/"elsewhere") in s.magnet[0]["path"]
        field = simulation.run(d, v, s)
        np.testing.assert_allclose(field["electric_v_m"], 1.)
        np.testing.assert_allclose(field["magnetic_t"][:, :, 2], .12)


def test_report_only_preserves_population_and_discontinuities(tmp_path):
    pid = 2**53+1
    source = Source(shape="table", rows=tuple((i, 1., 0., 0., 0., 0., 0., 0., 1000.) for i in (9, pid)))
    report = simulation.run(None, None, Study(source=source, duration_s=3e-6, samples=5))
    report["work"] = str(tmp_path/"trial")
    report["tasks"] = [dict(work=report["work"], kind="solve", method="example", reused=False)]
    report["track_paths"] = np.array([[0, 5], [5, 7], [7, 10]])
    path = tmp_path/"report.msproj.zip"
    projects.save_bundle(path, report=report, track_ids=[pid])
    files, _ = projects.open_bundle(path, tmp_path/"offline")
    data = jobs.detached_report(files["result.h5"])
    assert data["trial"] == data["tasks"][0]["trial"] == "trial" and "work" not in data
    assert data["birth_id"].tolist() == [9, pid] and data["metrics"] == report["metrics"]
    assert data["particle_id"].tolist() == [pid]*5
    assert data["track_paths"].tolist() == [[0, 2], [2, 5]]
    with pytest.raises(ValueError, match="distinct IDs"):
        projects.save_bundle(tmp_path/"unknown.msproj.zip", report=report, track_ids=[pid-1])
    path = tmp_path/"probes.msproj.zip"
    report.update(source_condition="A", retained_index=2, search_parameters=["source.mass_u"], best_values=[100.])
    record = projects.project(None, {"B": projects.condition(None, Study(electric_map={"path":"unused.h5"}))}, "B")
    with pytest.raises(ValueError, match="original condition"):
        projects.save_bundle(path, record, report=report)
    projects.save_bundle(tmp_path/"no-inactive-map.msproj.zip", record)
    projects.save_bundle(path, report=report, field_only=True)
    files, _ = projects.open_bundle(path, tmp_path/"field")
    data = jobs.detached_report(files["result.h5"])
    assert data["retained_index"] == 2 and data["best_values"] == [100.]
    assert "birth_id" not in data and "particle_id" not in data
    np.testing.assert_array_equal(data["electric_v_m"], report["electric_v_m"])


def test_external_map_cannot_escape_a_package(tmp_path):
    study = Study(electric="map", electric_map={"path": "../outside.h5"})
    record = projects.project(None, {"A": projects.condition(None, study)}, "A")
    name = "study.msproj.json"
    projects.save_project(tmp_path/name, record)
    ref = pin(tmp_path/name, name=name, revision="1")
    path = tmp_path/"external.msproj.zip"
    save_package(path, Contents({name: ref}), files={name: tmp_path/name})
    with pytest.raises(ValueError, match="relative field map"):
        projects.open_bundle(path, tmp_path/"target")
    assert not (tmp_path/"target").exists()
