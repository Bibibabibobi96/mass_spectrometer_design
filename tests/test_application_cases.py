from dataclasses import replace

import numpy as np
import pytest

from msdesign.application.cases import CASES
from msdesign.application.magnetics import save_magnetic_map
from msdesign.application.simulation import run
from msdesign.application.studies import Search, candidate, explore, parameters, proposal
from msdesign.components.ion_processor import ElectrodeChange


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


def test_pareto_uses_installed_limits_and_retains_the_matching_trajectory():
    inputs = CASES["R01 Axial plate gap and replay"]()
    search = Search(parameter="supply.Entrance/Bias.amplitude_v", values=(10., 12., 14., 16.),
                    metric="mean_time_s", direction="min", objectives=({"metric": "max_abs_voltage_v", "direction": "min"},),
                    constraints=({"metric": "overall_size_m", "upper": .02}, {"metric": "max_abs_voltage_v", "upper": 14.}))
    result = explore(*inputs, search)
    assert result["best_indices"] == (0, 1, 2) and result["retained_index"] == 2
    assert result["best_values"] == (14.,) and result["metrics"]["size_z_m"] == pytest.approx(.012)
    assert result["metrics"] == result["candidates"][2]["metrics"]
    np.testing.assert_allclose(result["potential_v"][0], [12.6, 7., 1.4])
    with pytest.raises(ValueError, match="Pareto"):
        explore(*inputs, replace(search, mode="optimize"))


def test_voltage_peak_requires_a_calibrated_isolated_response():
    design, drives, study = CASES["R12 Collector and pulse readout"]()
    search = Search(parameter="source.pulse_s", values=(2.e-7, 0.), metric="resolving_power")
    with pytest.raises(ValueError, match="references"):
        explore(design, drives, study, search)
    result = explore(design, drives, study, replace(search, tof_references=((4.e-7, 81.), (8.e-7, 324.))))
    assert result["candidates"][0]["eligible"] is None and result["best_indices"] == (1,)
    assert result["metrics"]["resolving_power"] == pytest.approx(37.1386649)


def test_processor_transfer_uses_right_hand_gas_at_split():
    original = CASES["R05 Two-pressure processor transfer"]()
    _, _, study = candidate(*original, "gas.pressures_pa[1]", .5)
    x, y, z = study.plane.center_m
    gas = run(None, None, replace(study, backend="reference", action="field", electric="uniform",
                                  points_m=((x-.001, y, z), (x, y, z), (x+.001, y, z))))
    np.testing.assert_allclose(gas["density_m3"]/gas["density_m3"][1], [2., 1., 1.])
    assert original[2].gas.pressures_pa == (1., .2)


def test_processor_sweep_follows_named_electrode_through_reordering_and_removal():
    design, drives, study = CASES["R05 Two-pressure processor transfer"]()
    ip = design.extract("ip")
    pull, push = ElectrodeChange("pull"), ElectrodeChange("push")
    sag = "design.ip.changes.pull.edge_sag_m"
    shift = "design.ip.changes.pull.adjustment.translation_m[1]"
    axes = Search(parameter=sag, values=(.0001,), extra=(dict(parameter=shift, values=(.00002,)),))
    for changes in ((pull, push), (push, pull), (pull,)):
        base = design.with_part("ip", replace(ip, changes=changes))
        values = parameters(base, drives, study)
        assert values[sag] == values[shift] == 0.
        new, _, _ = proposal(base, drives, study, axes, (.0001, .00002))
        edited = {c.name: c for c in new.extract("ip").changes}
        assert edited["pull"].edge_sag_m == .0001
        assert tuple(edited["pull"].adjustment.translation_m) == (0., .00002, 0.)
        assert base.extract("ip").changes == changes
        if push in changes:
            assert edited["push"] == push
    without_pull = design.with_part("ip", replace(ip, changes=(push,)))
    with pytest.raises(ValueError, match="pull"):
        candidate(without_pull, drives, study, sag, .0001)


def test_two_stage_reflection_passes_grids_and_hits_detector():
    device, drives, study = CASES["R06 Axial OA and two-stage reflection"]()
    size = "design.accelerator.aperture_size_m."
    wide, _, _ = candidate(device, drives, study, size+"x", .009)
    assert wide.accelerator.planes[0].half_widths_m == pytest.approx((.0045, .004))
    port = "design.accelerator.port_size_m."
    tall, _, _ = candidate(device, drives, study, port+"z", .002)
    assert tall.accelerator.port_size_m == (.003, .002)
    round_oa = replace(device, accelerator=replace(device.accelerator, aperture_size_m=(.008,), port_size_m=(.003,)))
    assert parameters(round_oa, drives, study)[size+"diameter"] == .008
    assert parameters(round_oa, drives, study)[port+"diameter"] == .003
    with pytest.raises(ValueError, match="port_size"):
        candidate(round_oa, drives, study, port+"y", .002)
    with pytest.raises(ValueError, match="aperture_size"):
        candidate(round_oa, drives, study, size+"x", .009)
    variant, wired, _ = candidate(device, drives, study, "design.accelerator.shield_gap_m", .0015)
    assert variant.accelerator.bodies[-1].shape.width_m == pytest.approx(.017)
    for t in (0., 3.e-6):
        assert wired.voltages_v(t)["oa", "grounded_shield"] == 0.
    result = run(device, drives, study)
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
