from dataclasses import replace

import numpy as np
import pytest

from msdesign.application.cases import CASES
from msdesign.application.magnetics import save_magnetic_map
from msdesign.application.simulation import run
from msdesign.application.studies import Search, candidate, proposal


def test_shared_trim_and_installed_reverse_lead():
    design, drives, study = CASES["R01 Shared trim plates"]()
    direct = replace(study, action="voltages", backend="reference")
    values = run(design, drives, direct)
    assert values["voltage_groups"] == ["stage/rear/bias", "stage/front/bias"]
    np.testing.assert_array_equal(values["voltages_v"][0], [12., -9.])
    changed = candidate(design, drives, study, "supply.stage/rear/trim.amplitude_v", -5.)
    np.testing.assert_array_equal(run(*changed[:2], direct)["voltages_v"][0], [-5., 8.])
    rewired = candidate(design, drives, study, "design.stage.front.gains[1][1]", 1.)
    np.testing.assert_array_equal(run(*rewired[:2], direct)["voltages_v"][0], [12., 15.])


def test_joint_rf_lens_and_mount_proposal():
    design, table, study = CASES["R03 RF quadrupole and lens"]()
    axes = Search(parameter="supply.A/rf.amplitude_v", values=(1., 2.), extra=(
        dict(parameter="supply.lens/central.amplitude_v", values=(-2., -3.)),
        dict(parameter="design.lens.placement.rotation_rad[1]", values=(0., .001))))
    adjusted, tuned, _ = proposal(design, table, study, axes, (2., -3., .001))
    v = tuned.voltages_v(.25e-6)
    assert (v["A", "even"], v["A", "odd"], v["lens", "central"]) == (2., -2., -3.)
    assert adjusted.instances["lens"][1].rotation[0, 2] == pytest.approx(np.sin(.001))
    assert design.instances["lens"][1].rotation[0, 2] == 0.


def test_processor_transfer_uses_right_hand_gas_at_split():
    original = CASES["R05 Two-pressure processor transfer"]()
    _, _, study = candidate(*original, "gas.pressures_pa[1]", .5)
    x, y, z = study.plane.center_m
    gas = run(None, None, replace(study, backend="reference", action="field", electric="uniform",
                                  points_m=((x-.001, y, z), (x, y, z), (x+.001, y, z))))
    np.testing.assert_allclose(gas["density_m3"]/gas["density_m3"][1], [2., 1., 1.])
    assert original[2].gas.pressures_pa == (1., .2)


def test_two_stage_reflection_passes_grids_and_hits_detector():
    result = run(*CASES["R06 Axial OA and two-stage reflection"]())
    assert set(result["hit_id"]) == {1, 2, 3}
    assert set(result["hit_direction"]) == {-1}
    assert set(result["end_target"]) == {"detector/plate"}
    assert result["metrics"]["mean_time_s"] == pytest.approx(35.08848e-6)
    rows = result["grid_name"] == "mirror/midgrid_1"
    assert set(zip(result["grid_id"][rows], result["grid_direction"][rows])) == {
        (i, d) for i in (1, 2, 3) for d in (-1, 1)}
    np.testing.assert_array_equal(result["event_id"], [1, 2, 3])


def test_magnetic_lens_compares_same_births_at_fixed_aperture(tmp_path):
    design, drives, study = CASES["R08 Current-loop magnetic lens"]()
    study = replace(study, electric_v_m=(0., 0., 10.))
    on = run(design, drives, study)
    off = run(design, drives, replace(study, magnet=()))
    item = save_magnetic_map(tmp_path/"coil.h5", study.magnet, study.bounds_m, (9, 9, 33))
    mapped = run(design, drives, replace(study, magnet=(item,)))
    assert on["birth_digest"] == off["birth_digest"]
    assert on["metrics"]["transmission"] == off["metrics"]["transmission"] == 1.
    assert on["metrics"]["rms_radius_m"] < off["metrics"]["rms_radius_m"]
    np.testing.assert_array_equal(mapped["hit_id"], on["hit_id"])
    np.testing.assert_allclose(mapped["magnetic_t"], on["magnetic_t"], rtol=0., atol=2e-15)
    np.testing.assert_allclose(mapped["hit_position_m"], on["hit_position_m"], rtol=0., atol=2e-7)
