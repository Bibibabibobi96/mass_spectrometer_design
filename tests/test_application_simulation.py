from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from msdesign.application.conditions import GasSettings, Source, Study, axial_example
from msdesign.application.simulation import births, run
from msdesign.application.studies import Search, candidate, explore, parameters, reassess


def test_dimensions_and_probe_studies_are_independent_of_particle_tracking():
    design, drives, study = axial_example()
    field = replace(study, action="field")
    voltage = Search(parameter="supply.Entrance/Bias.amplitude_v", values=(10., 12.), metric="peak_field_v_m")
    assert explore(design, drives, field, voltage)["metrics"]["mean_field_v_m"] == pytest.approx(1200.)
    with pytest.raises(ValueError, match="Unavailable"):
        explore(design, drives, field, replace(voltage, minimum_transmission=.5))
    pytest.importorskip("cadquery")
    geometry = replace(study, action="geometry", electric="electrodes")
    depth = Search(parameter="design.Collector.placement.translation_m[2]",
                   values=(.01, .012), metric="min_clearance_m")
    report = explore(design, None, geometry, depth)
    assert report["best_value"] == .012 and "birth_id" not in report
    assert report["search_quantities"][depth.parameter]["display_unit"] == "mm"
    with pytest.raises(ValueError, match="Intersecting"):
        explore(design, None, geometry, replace(depth, values=(-.0005,)))


def test_table_identity_weighted_crossing_and_single_mode():
    rows = ((2**53+1, 3., 0., 0., 0., 0., 0., 0., 4000.),
            (7, 1., 0., .0011, 0., 0., 0., 0., 4000.))
    original = Study(source=Source(shape="table", rows=rows), max_step_s=1.e-7)
    study = Study(**json.loads(json.dumps(asdict(original))))
    result = run(None, None, study)
    assert result["hit_id"].tolist() == [2**53+1]
    assert result["metrics"]["transmission"] == .75
    assert result["metrics"]["final_transmission_upper"] == 1.
    assert "final_transmission" not in result["metrics"]
    wider = run(None, None, replace(study, plane=replace(study.plane, radius_m=.002)))
    assert wider["metrics"]["final_transmission"] == 1.
    assert result["hit_time_s"][0] == pytest.approx(.5e-6)
    assert result["end_reason"].tolist() == ["duration", "duration"]
    assert "birth_id" not in run(None, None, replace(study, action="field"))
    with pytest.raises(ValueError, match="native"):
        run(None, None, replace(study, electric="electrodes"))
    with pytest.raises(ValueError, match="independent|driven"):
        run(None, None, replace(study, action="replay"))


def test_installed_plates_with_collisions_and_replay():
    design, drives, study = axial_example()
    field = run(design, drives, replace(study, action="field"))
    np.testing.assert_allclose(field["potential_v"], [[9., 5., 1.]])
    np.testing.assert_allclose(field["electric_v_m"][0, :, 2], 1000.)
    motion = run(design, drives, replace(study, duration_s=2.5e-6, max_step_s=1.e-7))
    assert set(motion["end_target"]) == {"Collector/Plate"}
    replay = run(design, drives, replace(study, action="replay", gas=GasSettings(kind="uniform", pressure_pa=1.)))
    assert replay["trigger_s"] == min(replay["preflight_hit_time_s"])
    assert replay["effective_s"] == replay["trigger_s"] + study.replay.delay_s
    assert replay["metrics"]["collisions"] == len(replay["collision_id"]) > 0
    assert replay["hit_time_s"][-1] != replay["preflight_hit_time_s"][-1]
    assert drives.channels["Entrance", "Bias"].amplitude_v == 10.


def test_immutable_candidates_reuse_ties_and_budget():
    model, table, condition = axial_example()
    condition = replace(condition, max_step_s=1.e-7)
    key = "supply.Entrance/Bias.amplitude_v"
    assert parameters(model, table, condition)[key] == 10.
    _, new_table, _ = candidate(model, table, condition, key, -4.)
    assert new_table.voltages_v(0.)["Entrance", "Bias"] == -4.
    result = explore(model, table, condition, Search(values=(5., 10., 15., 5.), minimum_transmission=.9))
    assert result["best_indices"] == (1, 2)
    assert result["candidates"][3]["reused_from"] == 0
    assert not result["candidates"][0]["eligible"]
    assert reassess(result, absolute_errors={}).pending == (0, 1, 2, 3)
    checks = reassess(result, absolute_errors={(5.,): {"transmission": 0.},
                                             (10.,): {"transmission": .15},
                                             (15.,): {"transmission": .01}})
    assert checks.front == (2,) and checks.pending == (1,) and checks.rejected == (0, 3)
    assert result["best_indices"] == (1, 2)
    spread = Search(parameter="source.spread_ev", values=(1., 2., 1.), metric="energy_span_ev", direction="min",
                    extra=({"parameter": key, "values": (8., 12.)},),
                    constraints=({"metric": "mean_time_s", "lower": .75e-6, "upper": .8e-6},))
    result = explore(model, table, condition, spread)
    assert result["best_indices"] == (1, 5) and result["best_values"] == (1., 12.)
    assert result["candidates"][5]["reused_from"] == 1
    assert result["metrics"]["energy_span_ev"] == pytest.approx(1.06393875)
    local = Search(mode="optimize", metric="mean_time_s", direction="min", limit=5,
                   extra=(dict(parameter=key, lower=5., upper=20., start=10., step=5., resolution=1.),))
    result = explore(model, table, condition, local)
    assert result["search_reason"] == "budget_exhausted" and result["best_values"] == (15., 10.)
    assert result["candidates"][-1]["values"] == (10., 15.)
    np.testing.assert_array_equal(result["birth_position_m"], births(condition.source).position_m)
    with pytest.raises(ValueError, match="different parameters"):
        explore(model, table, condition, replace(local, parameter=key))


def test_review_keeps_indistinguishable_candidates_and_missing_bounds():
    model, drives, study = axial_example()
    s = Search(values=(12., 14., 16.), metric="mean_time_s", direction="min")
    report = explore(model, drives, study, s)
    assert report["best_indices"] == (2,)
    with pytest.raises(ValueError, match="objectives"):
        reassess(dict(report, objectives=()), absolute_errors={})
    bounds = {(energy,): {"mean_time_s": 1.e-7} for energy in (14., 16.)}
    checked = reassess(report, absolute_errors=bounds)
    assert checked.front == (1, 2) and checked.pending == (0,)
    with pytest.raises(ValueError, match="unknown candidate"):
        reassess(report, absolute_errors={(8.,): {"mean_time_s": 0.}})
    for invalid in (None, {"mean_time_s": -1.}, {"mean_time_ms": 1.}):
        with pytest.raises(ValueError, match="nonnegative"):
            reassess(report, absolute_errors={(14.,): invalid})
    complete = explore(model, drives, study, Search(values=(5., 14.), metric="final_transmission"))
    assert complete["candidates"][0]["eligible"] is None
    assert complete["best_indices"] == (1,)
