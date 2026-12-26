"""Exercise the study bindings and native request writers without launching a solver."""

from dataclasses import replace
import json
import sys

import numpy as np
import pytest

from msdesign.application.conditions import Study
from msdesign.application.examples import plates, rf_lens
from msdesign.application.native import NativeSettings, native_session
from msdesign.application.projects import condition, inputs, project
from msdesign.application.simulation import births, run
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.orthogonal_accelerator import ShieldedAccelerator
from msdesign.execution import Run
from msdesign.execution.resources import Resources
from msdesign.fields.drive import PulseDrive, StaticDrive



def test_installed_examples_round_trip_without_native_authority(tmp_path):
    from msdesign.application import jobs

    for example in (plates, rf_lens):
        design, table, study = example()
        model = project(design, {"base": condition(table, study)}, "base")
        a, d, s, _ = inputs(json.loads(json.dumps(model)))
        assert a.electrical("Instrument")[1] == d.wiring
        assert births(s.source).birth_digest == births(study.source).birth_digest
        with pytest.raises(ValueError, match="scope"):
            run(a, d, s)
        if example is plates:
            with pytest.raises(ValueError, match="SIMION flights"):
                jobs.start(tmp_path/"denied", model, dict(executable=sys.executable, seed_iob=sys.executable))
            assert not (tmp_path/"denied").exists()
            with pytest.raises(ValueError, match="MiB"):
                NativeSettings(solve_limit=1).check_new_submission("comsol", "field")
            with pytest.raises(ValueError, match="2 SIMION"):
                NativeSettings(fly_limit=1).check_new_submission("simion", "replay")
            assert set(d.voltages_v(0.).values()) == {-9., 12.}
            assert births(s.source).particle_id[1] == 9007199254740993
        else:
            v = d.voltages_v(.25e-6)
            assert v["A", "even"] == -v["A", "odd"] != 0 and v["lens", "central"] == -2.


def test_native_report_and_motion_keys_follow_electrode_method(monkeypatch):
    from msdesign.application import jobs, native

    monkeypatch.setattr(native, "native_files", lambda *args: ())
    design, table, simion = plates()
    mesh = replace(simion, backend="comsol")
    volume = replace(mesh, accuracy={"overall_m": .0001})

    def preview(study, label="base"):
        return jobs.preview(project(design, {label: condition(table, study)}, label), {})

    fixed = preview(mesh)
    for study, method in ((simion, "_SIMION_ELECTRODES"), (volume, "_COMSOL_VOLUME")):
        current = preview(study)
        assert preview(study, "renamed")["key"] == current["key"]
        with pytest.raises(ValueError, match="physical count"):
            preview(replace(study, analysis={"mode": "counts"}))
        packets = replace(study, source=replace(study.source, weight_kind="count"))
        with pytest.raises(ValueError, match="weighted"):
            run(design, table, replace(packets, analysis={"mode": "adc"}), native=lambda *a, **kw: pytest.fail())
        assert preview(replace(packets, analysis={"mode": "expectation"}))["motion_key"] == preview(packets)["motion_key"]
        with monkeypatch.context() as old:
            old.setattr(jobs, method, jobs._METHOD)
            previous = preview(study)
            assert previous["key"] != current["key"] and previous["motion_key"] != current["motion_key"]
            assert preview(mesh) == fixed


def test_emission_and_first_event_products_keep_full_parent_weights():
    from msdesign.application import jobs
    from msdesign.application.cases import CASES
    from msdesign.application.emission import contributions, electron_study, ion_study
    from msdesign.application.studies import Search, parameters, proposal
    from msdesign.physics.collisions.ionization import nitrogen_parent_ion
    from msdesign.physics.species import electron
    from msdesign.tracing.motion import MotionOrigin, SampledTrack
    from msdesign.tracing.terminal import TrackEnd

    design, drives, study = CASES["R07 Gun and EI cell electrostatics"]()
    settings = study.resolved(design)
    np.testing.assert_allclose(settings.bounds_m, ((-.009, -.009, -.021), (.009, .009, .006)))
    gun = design.extract("gun")
    shifted = design.with_part("gun", replace(gun, optics=replace(gun.optics,
                               anode=replace(gun.optics.anode, thickness_m=gun.optics.anode.thickness_m+.0001))))
    expected = shifted.extract("gun", installed=True).placement.position(study.points_m)
    np.testing.assert_allclose(study.resolved(shifted).points_m, expected)
    assert not np.allclose(settings.points_m, expected)
    emitted = electron_study(design, study, emitter="gun/emitter", cell="cell", count=2)
    actual = emitted.resolved(design)
    physical = actual.source.origin
    beam = births(actual.source)
    assert beam.species == electron() and beam.birth_digest == physical["launch_digest"]
    np.testing.assert_allclose(beam.position_m, physical["surface_m"]+5.e-6*np.array(physical["normals"]))
    assert actual.plane.half_widths_m == (.003, .003) and actual.plane.radius_m is None
    frozen = electron_study(design, study, emitter="gun/emitter", cell="cell", count=2, follow_emitter=False)
    longer = design.with_part("cell", replace(design.extract("cell"), length_m=.008))
    follow, control = (s.resolved(longer) for s in (emitted, frozen))
    assert control.plane.center_m == follow.plane.center_m == (0., 0., .004)
    assert births(control.source).birth_digest == beam.birth_digest
    np.testing.assert_allclose(births(follow.source).position_m, beam.position_m-[0., 0., .001])
    assert not emitted.source.rows and len(frozen.source.rows) == 2

    def preview(inputs):
        record = project(design, {"A": condition(drives, replace(inputs, backend="simion"))}, "A")
        return jobs.preview(record, dict(executable=sys.executable, seed_iob=sys.executable))

    initial = preview(emitted)
    assert initial == preview(frozen) and initial["sample_bytes"] == 2*study.samples*64
    assert preview(replace(emitted, source=replace(emitted.source, birth_s=0))) == initial
    assert preview(replace(emitted, source=replace(emitted.source, birth_s=3.e-8)))["motion_key"] != initial["motion_key"]
    axes = ("source.birth_s", "source.temperature_k", "source.offset_m")
    changes = (1.e-9, 3375., 2.e-6)
    scan = Search(parameter=axes[0], values=changes[:1],
                  extra=tuple(dict(parameter=k, values=(v,)) for k, v in zip(axes[1:], changes[1:])))
    d, _, changed = proposal(design, drives, emitted, scan, changes)
    adjusted = births(changed.resolved(d).source)
    np.testing.assert_array_equal(adjusted.time_s, [1.e-9, 1.e-9])
    np.testing.assert_allclose(adjusted.velocity_m_s, beam.velocity_m_s*np.sqrt(3375./2700.))
    np.testing.assert_allclose(adjusted.position_m, physical["surface_m"]+2.e-6*np.array(physical["normals"]))
    assert not set(axes).intersection(parameters(design, drives, frozen))
    with pytest.raises(ValueError, match="population"):
        births(replace(control.source, rows=control.source.rows[::-1]))
    with pytest.raises(ValueError, match="recipe"):
        replace(emitted, source=control.source).resolved(longer)
    timed = replace(emitted, source=replace(emitted.source, birth_s=3.e-8, count=3))
    saved = project(longer, {"t": condition(None, timed)}, "t")
    d, _, opened, _ = inputs(json.loads(json.dumps(saved)))
    generated = births(opened.resolved(d).source)
    np.testing.assert_array_equal(generated.time_s, [3.e-8]*3)
    np.testing.assert_array_equal(generated.position_m[:2], births(follow.source).position_m)

    # One supplied electron passes through 6 mm of cold gas. The heavier parent misses it.
    velocity = 5.e6
    rows = ((7, 1., 0., 0., 0., -.005, 0., 0., velocity), (9, 3., 0., .004, 0., -.005, 0., 0., velocity))
    supplied = replace(frozen, source=replace(frozen.source, rows=rows, origin={}))
    origin = MotionOrigin(births(supplied.source), "source")
    times = np.linspace(0., 2.e-9, 21)
    tracks = [SampledTrack(times, p+times[:, None]*v, np.tile(v, (len(times), 1)),
                           TrackEnd(i, "duration", complete=True, stop_s=times[-1]), origin=origin)
              for i, p, v in zip(origin.source.particle_id, origin.source.position_m, origin.source.velocity_m_s)]
    result = ion_study(design, supplied, tracks, cell="cell")
    assert not any(name.startswith("source.") for name in parameters(design, drives, result))
    ions = births(result.source)
    assert ions.species.kind == "N2+" and len(ions.weight) == 3 and result.resolved(design).plane.normal == (1., 0., 0.)
    assert np.all(np.abs(ions.position_m[:, 2]) < .003)
    assert {event["parent_id"] for event in result.source.origin["events"]} == {7}
    area = nitrogen_parent_ion(primary_fraction=.5).area(velocity)
    expected = -np.expm1(-1.e19*area*.006)
    np.testing.assert_allclose(ions.weight, expected/3)
    np.testing.assert_allclose(contributions(supplied.source, result.source, [1]), [expected/12, 0.])
    with pytest.raises(ValueError, match="population"):
        contributions(actual.source, result.source, [1])


def test_grid_study_projects_every_surface_and_uses_the_lab_clock(tmp_path, monkeypatch):
    from msdesign.adapters.comsol import geometry
    from msdesign.application.studies import _max_voltage

    oa = ShieldedAccelerator(edges_m=(-.0015, -.0005, .0005, .0015), plate_size_m=(.003, .003),
                             aperture_size_m=(.002, .002), port_size_m=(.003, .0005))
    design = Assembly((Mount("source", oa),))
    table = design.wiring().bind(dict.fromkeys(design.wiring().inputs, StaticDrive(0.)) |
                                 {("source", "exit_grid"): PulseDrive(7., 3.e-6, 4.e-6)})
    study = Study(electric="electrodes", backend="simion", action="field", pitch_m=.00025, time_s=3.e-6)
    assert _max_voltage(table, study, {}) == 7.
    assert _max_voltage(table, replace(study, time_s=0.), {}) == 0.
    settings = NativeSettings(executable=sys.executable, bin_dir=str(tmp_path), version="offline")
    batch = tmp_path/"batch"

    def collect(owner, op, **options):
        assert not owner.space.exploration
        work = owner.root/op.kind
        work.mkdir()
        op.prepare(work)
        if op.kind == "prepare":
            groups = json.loads((work/"field.json").read_text())["groups"]
            assert groups == [["source", name] for name in oa.groups]
            for i in range(len(groups)+1):
                (work/f"field.pa{i}").write_bytes(b"fixture")
        else:
            assert op.kind == "read" and options["upstream"] == "prepare"
            assert "[5]=7" in (work/"points.lua").read_text()
            samples = {"xyz_m_V_Exyz_V_m": [[.005, .005, .005, 1., 2., 3., 4.]]}
            (work/"field_samples.json").write_text(json.dumps(samples))
        return work

    monkeypatch.setattr(Run, "submit", collect)
    result = run(design, table, study, native=native_session(batch, settings, study))
    assert [t["kind"] for t in result["tasks"]] == ["prepare", "read"]
    np.testing.assert_array_equal(result["points_m"], study.points_m)
    np.testing.assert_array_equal(result["electric_v_m"], [[[2., 3., 4.]]])
    for program in ("comsolcompile.exe", "comsolbatch.exe"):
        (tmp_path/program).write_bytes(b"fixture")

    def stage(owner, op, **options):
        plan = owner.space.estimate(owner.root, op, available=lambda: Resources(1, None, None))
        if op.kind != "compile":
            assert plan.exploratory and plan.peak == 2048 << 20
        work = owner.root/op.method
        work.mkdir()
        op.prepare(work)
        if op.kind == "compile":
            next(work.glob("*.java")).with_suffix(".class").write_bytes(b"fixture")
        else:
            cfg = dict(row.split("=", 1) for row in (work/"input.properties").read_text().splitlines())
            assert cfg["grids"] == "3"
            if op.kind == "prepare":
                assert float(cfg["b2.volume"]) > 0 and cfg["b2.edge_check"] == "on"
            if op.kind == "solve":
                assert [cfg[f"grid{i}"] for i in range(3)] == ["group1", "group3", "group4"]
                assert cfg["label.group4"] == "source/exit_grid"
                raise InterruptedError("Stop before solve")
            (work/"geometry.mph").write_bytes(b"fixture")
        return work

    monkeypatch.setattr(Run, "submit", stage)
    monkeypatch.setattr(geometry, "verify_geometry", lambda *args: None)
    transient = replace(study, backend="comsol", action="trace")
    native = native_session(batch, replace(settings, exploration_mib=2048), transient)
    with pytest.raises(ValueError, match="field recovery"):
        run(design, table, replace(transient, recover_field=True), native=native)
    with pytest.raises(InterruptedError, match="before solve"):
        run(design, table, transient, native=native)
