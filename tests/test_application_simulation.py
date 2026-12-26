from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from msdesign.application.conditions import GasSettings, Source, Study, axial_example
from msdesign.application.simulation import births, run
from msdesign.application.studies import Search, candidate, explore, parameters


def test_table_identity_weighted_crossing_and_single_mode():
    rows = ((2**53+1, 3., 0., 0., 0., 0., 0., 0., 4000.),
            (7, 1., 0., .0011, 0., 0., 0., 0., 4000.))
    original = Study(source=Source(shape="table", rows=rows), max_step_s=1.e-7)
    study = Study(**json.loads(json.dumps(asdict(original))))
    result = run(None, None, study)
    assert result["hit_id"].tolist() == [2**53+1]
    assert result["metrics"]["transmission"] == .75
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
