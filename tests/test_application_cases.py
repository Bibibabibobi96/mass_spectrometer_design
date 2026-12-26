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
    rewired = candidate(design, drives, study, "design.stage.front.gains.trim.gain", 1.)
    np.testing.assert_array_equal(run(*rewired[:2], direct)["voltages_v"][0], [12., 15.])
    for local in (replace(direct, action="geometry"), replace(direct, action="field", electric="uniform")):
        assert "design.stage.front.gains.trim.gain" not in parameters(design, drives, local)
    fixed = replace(study, action="field", electric="uniform", backend="reference",
                    bindings={"probes": ("stage/front", "origin")})
    with pytest.raises(ValueError, match="does not move"):
        explore(design, None, fixed, Search(parameter="design.stage.rear.bodies.left.shape.width_m",
                                           values=(.0028,), metric="mean_field_v_m"), evaluate=pytest.fail)
    bad = candidate(design, drives, study, "design.stage.front.placement.translation_m[2]", -.007)
    with pytest.raises(ValueError, match="Intersecting solids"):
        explore(*bad, Search(parameter="supply.stage/front/bias.amplitude_v", values=(4.,)), evaluate=pytest.fail)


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
    model, _, trial = candidate(*inputs, "design.Collector.placement.translation_m[2]", .015)
    assert trial.resolved(model).axial_z_m == pytest.approx((0., .015))
    assert trial.resolved(model).plane.center_m == inputs[2].plane.center_m
    tilted, _, _ = candidate(*inputs, "design.Collector.placement.rotation_rad[1]", .002)
    with pytest.raises(ValueError, match="lab Z"):
        trial.resolved(tilted)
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
    study = study.resolved(original[0])
    x, y, z = study.plane.center_m
    gas = run(None, None, replace(study, backend="reference", action="field", electric="uniform",
                                  points_m=((x-.001, y, z), (x, y, z), (x+.001, y, z))))
    np.testing.assert_allclose(gas["density_m3"]/gas["density_m3"][1], [2., 1., 1.])
    assert original[2].gas.pressures_pa == (1., .2)


def test_bound_processor_tracks_the_reopened_candidate_in_all_three_axes(tmp_path):
    from msdesign.application import projects
    from msdesign.application.diagnostics import preview
    from msdesign.geometry.placement import Placement, YZ_TO_X

    design, drives, study = CASES["R05 Two-pressure capture and quench"]()
    origin = preview(study, design=design)
    scan = Search(parameter="design.ip.low_m", values=(.02,), extra=(
        dict(parameter="design.ip.high_m", values=(.018,)), dict(parameter="design.ip.extraction_offset_m", values=(.001,))))
    changed, table, inputs = proposal(design, drives, study, scan, (.02, .018, .001))
    pose = Placement(YZ_TO_X, (.01, .03, -.01))
    changed = replace(changed, mounts=(replace(changed.mounts[0], placement=pose),))
    path = tmp_path/"ip.json"
    projects.save_project(path, projects.project(changed, {"A": projects.condition(table, inputs)}, "A"))
    model, _, saved, _ = projects.inputs(projects.open_project(path))
    current = saved.resolved(model)
    assert current.resolved(model) is current and saved.bindings["gas"] == ["ip", "pressure_split"]
    assert current.gas.axis == (0., 1., 0.) and current.gas.knots_m == (.03,)
    assert current.replay.capture["center_m"] == pytest.approx((.011, 0., 0.))
    assert current.plane.center_m == pytest.approx((.01, .041, -.006))
    assert current.plane.normal == (0., 0., 1.)
    assert current.points_m[0] == pytest.approx((.01, .041, -.01))
    assert current.bounds_m[0][1] == pytest.approx(.011)
    batch = preview(saved, design=model)
    np.testing.assert_allclose(pose.local_position(batch["birth_position_m"]),
                               origin["birth_position_m"]+(.004, 0., 0.), atol=1.e-17)
    np.testing.assert_array_equal(batch["birth_velocity_m_s"], pose.vector(origin["birth_velocity_m_s"]))
    assert study.resolved(design).plane.center_m == pytest.approx((.007, .004, 0.))
    with pytest.raises(ValueError, match="references"):
        replace(saved, bindings={"plane": ("ip", "lost")}).resolved(model)
    with pytest.raises(ValueError, match="recorded"):
        replace(saved, source=replace(saved.source, origin={"trial": "measured"})).resolved(model)


def test_installed_path_and_fixed_lab_probes_are_independent():
    from msdesign.application.diagnostics import preview
    from msdesign.application.conditions import Source
    from msdesign.geometry.placement import Placement, YZ_TO_X

    design, _, study = CASES["R04 U-shaped octupole"]()
    pose = Placement(YZ_TO_X, (.01, .03, -.01))
    tilted = replace(design, mounts=(replace(design.mounts[0], placement=pose),))
    before, after = (preview(study, design=d) for d in (design, tilted))
    np.testing.assert_allclose(after["points_m"], pose.position(before["points_m"]))
    assert after["hit_plane"]["center_m"] == pytest.approx(pose.position((-.006, 0., 0.)))
    assert after["hit_plane"]["normal"] == (0., 0., -1.)
    with pytest.raises(ValueError, match="fixed probes"):
        replace(study, points_m=((0., 0., 0.),)).resolved(tilted)
    bound = replace(study, source=Source(extent_m=(.001, .0005, 0.), half_angle_rad=.4),
                    bindings=dict(source=("A","entrance"), plane=("A","exit")), points_m=((.02, 0., 0.),))
    x, y = (preview(bound, design=d) for d in (design, tilted))
    assert x["points_m"] == y["points_m"] == bound.points_m
    np.testing.assert_allclose(y["birth_position_m"], pose.position(x["birth_position_m"]))
    np.testing.assert_allclose(y["birth_velocity_m_s"], pose.vector(x["birth_velocity_m_s"]))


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
    shape = next(b.shape for b in ip.bodies if b.name == "pull")
    custom = design.with_part("ip", replace(ip, changes=(ElectrodeChange("pull", shape=shape),)))
    stock = "design.ip.pull_slit_m[1]"
    assert stock in parameters(design, drives, study) and stock not in parameters(custom, drives, study)
    with pytest.raises(ValueError, match="pull_slit"):
        candidate(custom, drives, study, stock, .0011)
    without_pull = design.with_part("ip", replace(ip, changes=(push,)))
    with pytest.raises(ValueError, match="pull"):
        candidate(without_pull, drives, study, sag, .0001)


def test_shield_sweep_distinguishes_named_and_nested_installations():
    from msdesign.assemblies.assembly import Assembly, Mount

    design, _, study = CASES["R05 Two-pressure processor transfer"]()
    ip = design.extract("ip")
    pair = Assembly((Mount("ion.ip", ip), Mount("ion", Assembly((Mount("ip", ip),)))))
    edited, _, _ = candidate(pair, None, study, "design.ion%2Eip.shield_half_size_m.y", .004)
    assert edited.extract("ion.ip").shield_half_size_m == (.004, .003)
    assert edited.extract("ion/ip") == ip


def test_two_stage_reflection_passes_grids_and_hits_detector():
    device, drives, study = CASES["R06 Axial OA and two-stage reflection"]()
    size = "design.accelerator.aperture_size_m."
    plate = "design.accelerator.plate_size_m.x"
    with pytest.raises(ValueError):
        candidate(device, drives, study, plate, .007)
    for (k, x), (j, y) in (((plate, .007), (size+"x", .004)), ((size+"x", .004), (plate, .007))):
        search = Search(parameter=k, values=(x,), extra=(dict(parameter=j, values=(y,)),))
        edited, _, _ = proposal(device, drives, study, search, (x, y))
        assert edited.accelerator.plate_size_m[0] == .007
        assert edited.accelerator.aperture_size_m[0] == .004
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
    local = replace(device.accelerator, ring_centers_m=(.007, .013),
                    ring_sizes_m=(("ring_0002", .0007, (.006, .004)),))
    aperture = "design.ring_sizes_m.ring_0002.aperture."
    altered = candidate(local, None, study, aperture+"y", .005)[0]
    assert altered.ring_sizes_m == (("ring_0002", .0007, (.006, .005)),)
    circular = replace(local, ring_sizes_m=(("ring_0001", .001, None), ("ring_0002", .0007, (.006,))))
    assert parameters(circular, None, study)[aperture+"diameter"] == .006
    with pytest.raises(ValueError, match="aperture.x"):
        candidate(circular, None, study, aperture+"x", .007)
    mirror = replace(device.mirror, ring_sizes_m=(("stage2_ring_1", .001, .008),))
    radius = "design.ring_sizes_m.stage2_ring_1.bore_radius"
    assert candidate(mirror, None, study, radius, .009)[0].ring_sizes_m == (("stage2_ring_1", .001, .009),)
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


def test_scans_compare_actual_inputs_before_starting_a_solver():
    def evaluate(*_):
        pytest.fail("No effective change to installed inputs")

    for name, axis, value in (("R08 Uniform magnetic deflection", "design.window.height_m", .0001),
                              ("R07 EI extraction from supplied ions", "design.cell.width_m", .003)):
        with pytest.raises(ValueError, match="no effect"):
            explore(*CASES[name](), Search(parameter=axis, values=(value,)), evaluate=evaluate)
    sector = CASES["R08 Uniform magnetic deflection"]()
    study = Search(parameter="design.window.sweep_rad", values=(1.45,))
    assert explore(*sector, study)["best_value"] == 1.45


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


def test_mr_sweep_respects_shared_end_sections_and_fixed_knots():
    from msdesign.application.conditions import Study
    from msdesign.assemblies.designs.dual_stripe_mr_tof import AnalyzerDesign, DualStripeAnalyzer, StripeCut
    from msdesign.components.ion_mirror.planar_gridless import PlanarGridlessMirror, Plate
    from msdesign.components.stripe_corrector import StripeProfile
    from msdesign.geometry.curves import BSplineCurve

    plate = Plate(.05, .1, .003, (.03, .09))
    mirror = PlanarGridlessMirror((("a", plate), ("back", replace(plate, slot_m=None))), (.004,))
    edge = BSplineCurve(degree=2, knots=(0., 0., 0., .5, 1., 1., 1.),
                        control_points_m=((0., .02), (.02, .021), (.06, .021), (.08, .02)))
    outer = StripeProfile.flat_top(edge, .024)
    optics = DualStripeAnalyzer(mirror, .05, .04, outer, outer.scaled(.5), .04)
    cut = StripeCut(.004, .024)
    design = AnalyzerDesign(optics, cut, cut, None)
    study = Study()
    from msdesign.application.cases import _lp_drift
    from msdesign.assemblies.assembly import Alignment, Assembly, Mount, datums

    ip = CASES["R05 Two-pressure processor transfer"]()[0].extract("ip")
    line = Assembly((Mount("IP", ip), Mount("MR", design, Alignment("IP", "extraction", "drift", .03))))
    assert "MR/drift" in datums(line)
    old = _lp_drift().resolved(line)
    tuned = line.with_part("IP", replace(ip, extraction_offset_m=.0005))
    new = _lp_drift().resolved(tuned)
    assert new.plane.center_m == pytest.approx(tuned.frame("MR", "drift").translation_m)
    assert new.plane.center_m == pytest.approx((.0075, .0335, 0.))
    np.testing.assert_allclose(new.points_m, np.asarray(old.points_m)+(.0005, 0., 0.))
    assert new.source.rows[0][3:6] == pytest.approx(new.points_m[0])
    assert new.accuracy["refinements"][1][1][1] == pytest.approx((.0105, .0345, .003))

    axes = parameters(design, None, study)
    assert "design.optics.drift_length_m" not in axes
    assert not any("plates.back.size.offset_m" in k for k in axes)
    offset = "design.optics.mirror.plates.a.size.offset_m.x"
    assert candidate(design, None, study, offset, .001)[0].optics.mirror.plates[0][1].offset_m == (.001, 0.)
    lower = "design.optics.outer.lower."
    assert [k for k in axes if k.startswith(lower+"knots")] == [lower+"knots[3]"]
    assert lower+"control_points_m[0][0]" not in axes
    axis = lower+"control_points_m[0][1]"
    changed = candidate(design, None, study, axis, .019)[0]
    assert changed.outer == cut and changed.optics.outer.interval_m(0.) == (.019, .024)


def test_detector_sweep_omits_fixed_datums_and_voltage_endpoints():
    from msdesign.application.conditions import Study
    from msdesign.components.collector.collector import FaradayCup
    from msdesign.components.microchannel_plate.plate import MicrochannelPlate
    from msdesign.geometry.electrodes import AxialPotential
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.geometry.solids import Cylinder

    study = Study()
    cup = FaradayCup.cylindrical(.003, .01, wall_m=.001, floor_m=.002)
    axes = parameters(cup, None, study)
    assert set(k for k in axes if k.startswith("design.")) == {
        "design.radius_m", "design.depth_m", "design.wall_m", "design.floor_m"}
    wide = candidate(cup, None, study, "design.radius_m", .004)[0]
    assert wide.outer_radius_m == .005 and wide.cavity_m == ((0., .004), (.01, .004))
    free = FaradayCup(cup.outer_radius_m, cup.length_m, cup.cavity_m)
    assert free.electrodes == cup.electrodes and "design.cavity_m[0][0]" not in parameters(free, None, study)
    plate = MicrochannelPlate(Cylinder(.012, .001), ObservationPlane.axial("active", 0., radius_m=.01),
                              0., 0., boundary=AxialPotential("input", "output", ((0., 0.), (.5, .5), (1., 1.))),
                              basis="Piecewise linear")
    axes = parameters(plate, None, study)
    assert {k for k in axes if k.startswith("design.active.")} == {"design.active.radius_m", "design.active.inner_radius_m"}
    assert not any("fractions" in k for k in axes)
    axes = parameters(plate, None, replace(study, electric="electrodes", backend="comsol"))
    assert {k for k in axes if "fractions" in k} == {f"design.boundary.fractions[1][{i}]" for i in (0, 1)}


def test_aperture_follows_ring_hole_and_oriented_rectangle_through_collection():
    from msdesign.application.conditions import Plane, Source, Study
    from msdesign.application.simulation import observation_plane
    from msdesign.assemblies.assembly import Assembly, Mount
    from msdesign.components.collector.collector import PlanarCollector
    from msdesign.components.microchannel_plate.plate import MicrochannelPlate
    from msdesign.geometry.placement import Placement
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.geometry.solids import Box, Cylinder

    active = ObservationPlane.axial("active", 0., radius_m=.01, inner_radius_m=.002)
    ring = MicrochannelPlate(Cylinder(.012, .001), active, 0., 0., hole_radius_m=.001)
    rows = tuple((i, 1., 0., x, 0., .001, 0., 0., -2000.) for i, x in enumerate((0., .003), 1))
    study = Study(source=Source(shape="table", rows=rows, count=2),
                  plane=Plane("active", (0., 0., 0.), radius_m=None, direction=-1),
                  bindings=dict(plane=("part", "active")))
    result = run(ring, None, study)
    assert result["hit_id"].tolist() == [2] and result["hit_plane"]["inner_radius_m"] == .002
    search = Search(parameter="design.active.inner_radius_m", values=(.004,))
    with pytest.raises(ValueError, match="aperture"):
        explore(ring, None, study, search, evaluate=lambda *_: pytest.fail("Window changed before tracing"))

    def evaluate(model, _, setup):
        opening = observation_plane(setup.resolved(model))
        return dict(metrics=dict(transmission=float(opening.in_aperture((.003, 0., 0.)))))

    report = explore(ring, None, study, replace(search, vary_aperture=True), evaluate=evaluate)
    assert report["baseline_aperture"] == (.01, .002, None)
    assert report["candidates"][0]["aperture"] == (.01, .004, None) and report["metrics"]["transmission"] == 0.
    explicit = replace(study, plane=replace(study.plane, radius_m=.004))
    assert run(ring, None, explicit)["hit_id"].tolist() == [1, 2]

    window = ObservationPlane.axial("active", 0., center_xy_m=(.001, 0.), half_widths_m=(.002, .001))
    collector = PlanarCollector(Box(.006, .004, .0005), offset_m=.0002, active=window)
    pose = Placement(((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)), (0., 0., .001))
    device = Assembly((Mount("part", collector, pose),))
    placed = observation_plane(study.resolved(device))
    assert placed == window.placed(pose, instance="default")
    assert placed.in_aperture((.0009, .0029, .001))
    assert not placed.in_aperture((.0011, .001, .001))
    diagnostic = replace(study, bindings=dict(plane=("part", "incident"))).resolved(device)
    assert diagnostic.plane.center_m == pytest.approx((0., .001, .0012))
    with pytest.raises(ValueError, match="fit"):
        replace(collector, active=replace(window, center_m=(.002, 0., 0.)))
