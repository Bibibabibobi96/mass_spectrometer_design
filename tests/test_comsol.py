import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from msdesign.adapters.comsol.batch import compile_request
from msdesign.adapters.comsol.particle_tracing import particle_read, read_particles
from msdesign.adapters.comsol.plate import plate_run, read_plate
from msdesign.execution import Run as BatchRun
from msdesign.fields.plates import Plate
from msdesign.store.assets import Inputs, fingerprint
from research.comsol_particles.plate_evidence import REFERENCE_PLATE, verify_plate


def test_compile_reuse_and_read_only_staging(tmp_path):
    bin_dir = tmp_path / "COMSOL bin"
    bin_dir.mkdir()
    (bin_dir / "comsolcompile.exe").write_bytes(b"fixture")
    (bin_dir / "comsolbatch.exe").write_bytes(b"fixture")
    op = compile_request(bin_dir, identify=fingerprint, version="6.4.0-test", source_name="PlateRun")
    command = op.prepare(tmp_path)
    bytecode = tmp_path/"PlateRun.class"
    java = Path(command[1]).read_text(encoding="utf-8")
    assert java.startswith("import com.comsol")
    assert '.getString("V0")' in java and '.autoMeshSize()' in java
    assert 'evaluate("meshLevel")' not in java
    bytecode.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="(?i)usable class"):
        op.collect(tmp_path)
    bytecode.write_bytes(bytes.fromhex("cafebabe"))
    assert set(op.collect(tmp_path).products) == {"PlateRun.java", "PlateRun.class"}
    assert compile_request(bin_dir, identify=fingerprint, version="6.4.0-test", source_name="PlateRun").key == op.key
    assert compile_request(bin_dir, identify=fingerprint, version="6.4.1-test", source_name="PlateRun").key != op.key
    (bin_dir / "comsolcompile.exe").write_bytes(b"new compiler")
    with pytest.raises(ValueError, match="(?i)changed"):
        op.check_inputs()

    solved = tmp_path / "prior.mph"
    solved.write_bytes(b"original")
    work = tmp_path / "read"
    work.mkdir()
    particles = tmp_path/"ParticleRun.class"
    particles.write_bytes(bytes.fromhex("cafebabe"))
    with pytest.raises(ValueError, match="(?i)entry"):
        particle_read(bin_dir, bytecode, work, input_model=solved, inputs=Inputs(),
                      solution="sol2", dataset="pdset1", physics_id="cpt")
    plan = particle_read(bin_dir, particles, work, input_model=solved, inputs=Inputs(),
                         solution="sol2", dataset="pdset1", physics_id="cpt")
    assert plan.cwd / "batch.log" == plan.log
    assert plan.argv[plan.argv.index("-tmpdir") + 1] == str(plan.cwd)
    preferences = Path(plan.argv[plan.argv.index("-prefsdir") + 1])
    assert preferences.parent == plan.cwd
    assert (preferences / "comsol.prefs").read_text() == "security.external.filepermission=full\n"
    assert plan.model is None
    assert (plan.cwd / "input.mph").read_bytes() == b"original"
    from msdesign.adapters.comsol.batch import _model_request
    driver = tmp_path/"DriveRun.class"
    driver.write_bytes(particles.read_bytes())
    for action in ("field-read", "electrode-read"):
        read = _model_request(Inputs(), bin_dir, driver, "6.4.0-test", settings={"operation": action},
                              input_model=solved, space_bytes=None)
        argv = read.prepare(tmp_path/action)
        assert "-nosave" in argv and "-outputfile" not in argv
        roles = [role for role, _, _ in read.collect(tmp_path/action).outputs]
        assert roles == ["readback", "field"] + (["motion"] if action == "electrode-read" else [])
    assert "-nosave" in plan.argv and "-outputfile" not in plan.argv
    (plan.cwd / "input.mph").write_bytes(b"modified")
    assert solved.read_bytes() == b"original"

    from research.comsol_particles.compare import extract_candidate

    class Run(BatchRun):
        def submit(self, op, **options):
            assert not any(options.values())
            if op.kind == "compile":
                return tmp_path
            assert op.kind == "read" and op.growth[0].peak == solved.stat().st_size
            assert op.growth[1].peak == particles.stat().st_size
            assert any(p.peak >= 2534168224 and p.basis == "estimated" for p in op.growth)
            work = tmp_path / "particles"
            op.prepare(work)
            assert "block_frames=3484\n" in (work/"input.properties").read_text()
            info = work/"particles-info.json"
            layout = dict(time_rows=2, particle_slots=1, window_samples=3484)
            (work/"particles.jsonl").write_bytes(b"data")
            status = work/"ParticleRun.class.status"
            status.write_bytes(b"1\r\nError")
            (work/"process.log").write_bytes(b"MSDESIGN_COMSOL_LOAD_NS=32\n")
            assert not op.observe(work, 0).complete
            for duration in (b"", b"?", b"-1"):
                (work/"process.log").write_bytes(b"MSDESIGN_COMSOL_LOAD_NS="+duration+b"\nMSDESIGN_COMSOL_COMPLETE\n")
                assert not op.observe(work, 0).complete
            (work/"process.log").write_bytes(b"MSDESIGN_COMSOL_LOAD_NS=32\nMSDESIGN_COMSOL_COMPLETE\n")
            assert op.observe(work, 0).complete
            info.write_text(json.dumps(dict(layout, id_basis="pidx")))
            with pytest.raises(ValueError, match="(?i)numbering"):
                op.collect(work)
            info.write_text(json.dumps(dict(layout, id_basis="release_slot")))
            files = op.collect(work)
            assert "particles-info.json" in files.products and set(files.copies) == {particles.name, "input.mph"}
            assert status.name in files.products and all(status.name not in names for _, _, names in files.outputs)
            op.check_inputs()
            solved.write_bytes(b"replaced model")
            with pytest.raises(ValueError, match="(?i)changed"):
                op.check_inputs()
            return work

    run = Run(tmp_path)
    from msdesign.adapters.comsol.plate import sample_plate
    for forbidden in (run, run.scope("read", compile_first=True)):
        with pytest.raises(PermissionError):
            sample_plate(forbidden, bin_dir, "6.4.0-test", plate=REFERENCE_PLATE, mesh_level=7)
    output = extract_candidate(run, bin_dir, "6.4.0-test", solved)
    assert output == tmp_path/"particles"/"particles.jsonl"

    run = plate_run(bin_dir, bytecode, tmp_path / "plate", plate=REFERENCE_PLATE, mesh_level=7)
    assert run.model == run.cwd / "plate.mph"
    assert "-study" not in run.argv
    assert "operation=plate-solve" in (run.cwd / "input.properties").read_text()
    reader = plate_run(bin_dir, bytecode, tmp_path / "plate-read", input_model=solved, inputs=Inputs())
    for task in run, reader:
        local = Path(task.argv[task.argv.index("-inputfile")+1])
        assert local == task.cwd/bytecode.name and not local.samefile(bytecode)
        assert local.read_bytes() == bytecode.read_bytes()
        local.with_suffix(".class.status").write_text(task.cwd.name)
    assert not bytecode.with_suffix(".class.status").exists()
    assert (run.cwd/"PlateRun.class.status").read_text() == run.cwd.name
    assert "operation=plate-read" in (reader.cwd / "input.properties").read_text()
    assert reader.model is None


def _plate_file(path, left, right):
    rows = [[x*.01, y*.02, z*.02, left+x*(right-left), (left-right)*100, 0, 0]
            for x,y,z in ((.2,.3,.7),(.5,.5,.5),(.8,.7,.3))]
    path.write_text(json.dumps(dict(length_unit="m", bounds_m=[0,.01,0,.02,0,.02], left_face=1,
        right_face=6, tetrahedra=40, mesh_level=7, left_v=left, right_v=right, xyz_m_V_Exyz_V_m=rows)))


def test_coupled_save_only_binds_the_requested_model_after_start(tmp_path):
    from msdesign.adapters.comsol.batch import _observe, export_model
    from msdesign.adapters.comsol.coupled import read_emission, solve_emission
    settings = dict(richardson_a_m2_k2=1.1e6, iterations=10, emission_sites=20, velocity_samples=30, max_step_s=1e-8)
    for key in settings:
        with pytest.raises(ValueError, match="positive"):
            solve_emission(None, None, None, None, recover_field=True, **dict(settings, **{key: 0}))
    with pytest.raises(ValueError, match="tighter"):
        solve_emission(None, None, None, None, **settings, recover_field=True, initial_limit=(4e-10, 1e-8))
    work = tmp_path/"native"
    work.mkdir()
    (work/"input.properties").write_text("operation=coupled-solve\niterations=10\nemission=1.1e6\n")
    with pytest.raises(ValueError, match="sampling"):
        read_emission(None, None, None, work)
    model = work/"coupled.mph"
    model.write_bytes(b"saved model")
    log = work/"process.log"
    log.write_bytes(b"MSDESIGN_COMSOL_LOAD_NS=1\nMSDESIGN_COMSOL_SOLVE_START\nMSDESIGN_COMSOL_SAVED=coupled.mph\n")
    after_save = _observe(work, 1, operation="coupled-solve")
    assert not after_save.complete and after_save.starts == 1 and model.name in after_save.saved
    assert not _observe(work, 1, operation="electrode-solve").saved
    done = log.read_bytes() + b"MSDESIGN_COMSOL_COMPLETE\n"
    log.write_bytes(done)
    assert _observe(work, 0, operation="coupled-solve").complete
    log.write_bytes(done.replace(b"MSDESIGN_COMSOL_SAVED", b" Internal error 3 in DMUMPS_ANA_DRIVER\nMSDESIGN_COMSOL_SAVED"))
    fault = _observe(work, 0, operation="coupled-solve")
    assert fault.starts == 1 and not fault.complete and not fault.saved
    for invalid in (done.replace(b"MSDESIGN_COMSOL_SAVED=coupled.mph\n", b""),
                    done + b"MSDESIGN_COMSOL_SAVED=coupled.mph\n", done.split(b"\n", 1)[1]):
        log.write_bytes(invalid)
        proof = _observe(work, 0, operation="coupled-solve")
        assert not proof.saved and not proof.complete
    moved = export_model(work, tmp_path/"moved.mph")
    assert not moved.samefile(model) and moved.read_bytes() == model.read_bytes()
    with pytest.raises(FileExistsError):
        export_model(work, moved)


def test_plate_field_sign_and_reference(tmp_path):
    with pytest.raises(ValueError):
        Plate(.01, .02, True, 0.)
    path = tmp_path / "plate.json"
    _plate_file(path, 0, 100)
    plate = replace(REFERENCE_PLATE, left_v=0, right_v=100)
    check = verify_plate(read_plate(path, plate), plate)
    assert check.max_field_error_v_m == 0
    assert check.max_potential_error_v == 0
    path.write_text(path.read_text().replace("-10000", "10000"))
    with pytest.raises(ValueError, match="(?i)exceed tolerance"):
        verify_plate(read_plate(path, plate), plate)
    data = json.loads(path.read_text())
    levels = (0., -5.)
    data["left_sweep_v"] = levels
    data["samples"] = [[list(col), list(col)] for col in list(zip(*data["xyz_m_V_Exyz_V_m"]))[3:]]
    path.write_text(json.dumps(data))
    assert read_plate(path, plate, left_sweep_v=levels)[2][1][0] == -5.
    for required in ((), levels[::-1]):
        with pytest.raises(ValueError, match="sweep"):
            read_plate(path, plate, left_sweep_v=required)
    data["samples"][1].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incomplete"):
        read_plate(path, plate, left_sweep_v=levels)


def test_particle_windows_deduplicate_and_reject_mismatch(tmp_path):
    path = tmp_path / "particles.jsonl"
    (tmp_path / "particles-info.json").write_text(json.dumps(dict(time_rows=3, particle_slots=2, window_samples=2, id_basis="pidx")))
    header = [
        "window", "solution_index", "time_s", "slot", "particle_id",
        "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s",
    ]
    rows = [
        [window, index, index * 1e-6, slot, identity, 0, 0, index * 1e-3, 0, 0, 1000]
        for window, index in ((0, 1), (0, 2), (1, 2), (1, 3))
        for slot, identity in ((0, 2**53), (1, 2**53 + 1))
    ]
    path.write_text("\n".join(map(json.dumps, [header, *rows])))
    observations = list(read_particles(path))
    assert [row.solution_index for row in observations] == [1, 1, 2, 2, 3, 3]
    assert [row.particle_id for row in observations] == [2**53, 2**53 + 1] * 3

    from msdesign.adapters.comsol.particle_tracing import read_particle_ends
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion
    from msdesign.tracing.terminal import StopReason

    source = ParticleRelease(ion(100, 1), [37, 19], [1., 1.], [1e-6, 1e-6],
                             [(0,0,.001)]*2, [(0,0,1000)]*2)
    def ends():
        return read_particle_ends(path, source, native_ids=[2**53+1, 2**53], epoch_s=0.)

    assert all(e.complete and e.reason is StopReason.UNKNOWN and e.loss is None for e in ends())
    rows[-1][7] = None
    path.write_text("\n".join(map(json.dumps, [header, *rows])))
    first, second = ends()
    assert first.particle_id == 37 and first.last.time_s == 2e-6 and not first.complete
    assert first.stop_s is first.loss is None and second.complete
    assert second.last.time_s == 3e-6 and second.reason is StopReason.UNKNOWN

    # A finite last frame cannot erase the missing middle frame.
    rows[-1][7] = .003
    rows[3][7] = rows[5][7] = None
    path.write_text("\n".join(map(json.dumps, [header, *rows])))
    first, second = ends()
    assert first.last.time_s == 3e-6 and not first.complete and second.complete

    rows[5][7] = .002
    path.write_text("\n".join(map(json.dumps, [header, *rows])))
    with pytest.raises(ValueError, match="(?i)overlapping"):
        list(read_particles(path))

@pytest.mark.parametrize("defect", [None, "nan", "conflict", "reorder", "delayed", "lost", "unknown"])
def test_fixed_release_audit(tmp_path, defect):
    from importlib.util import module_from_spec, spec_from_file_location

    source = Path(__file__).resolve().parents[1] / "research/comsol_particles/compare.py"
    spec = spec_from_file_location("comsol_particle_audit", source)
    compare = module_from_spec(spec)
    spec.loader.exec_module(compare)
    comsol = tmp_path / "comsol"
    results = tmp_path / "results"
    comsol.mkdir()
    results.mkdir()
    (comsol / "ContractCandidate_release_from_data_file.txt").write_text(
        "1 0 2 0 0 -500\n2 0 2 0 0 -500\n"
    )
    times = [0, 1e-6, 2e-6, 3e-6, 4e-6]
    (comsol / "model.mph.postprocess.json").write_text(json.dumps({
        "solution_times_s": times, "detector_z_mm": 1, "particle_count": 2,
    }))
    events = [[1, "frozen_on_detector", 1, 2.5, 1, 0],
              [2, "frozen_on_detector", 1, 2.5, 2, 0]]
    if defect == "nan":
        events[0][3] = None
    if defect == "conflict":
        events.append([1, "frozen_on_detector", 1, 4, 1, 0])
    if defect == "unknown":
        events[0][1] = "unknown"
    with (results / "comsol_detector_events_ContractCandidate.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows([["Ion", "Event", "Hit", "TofUs", "XMm", "YMm"], *events])
    (tmp_path / "particles-info.json").write_text(json.dumps(dict(time_rows=5, particle_slots=2, window_samples=5, id_basis="pidx")))
    data = [["window", "solution_index", "time_s", "slot", "particle_id",
             "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"]]
    for index, (time, z) in enumerate(zip(times, [0.002, 0.0016, 0.0012, 0.001, 0.001]), 1):
        for slot in range(2):
            particle = slot + 1
            if defect == "reorder" and index == 2:
                particle = 3 - particle
            if defect == "delayed" and index == 1 and slot == 0:
                particle = None
            if defect == "lost" and index == 4 and slot == 0:
                continue
            data.append([0, index, time, slot, particle, (slot + 1) * 0.001, 0, z, 0, 0, -500])
    java = tmp_path / "particles.jsonl"
    java.write_text("\n".join(map(json.dumps, data)))
    if defect is None:
        assert compare.audit(java, tmp_path)["unique_particle_rows"] == 10
    else:
        with pytest.raises(ValueError):
            compare.audit(java, tmp_path)

def test_comsol_measurement_targets_include_offset_cuts_and_nested_sweeps():
    from msdesign.adapters.comsol.geometry import measurement_targets
    from msdesign.geometry.curves import Helix, Path
    from msdesign.geometry.electrodes import Body, Electrode, ElectrodeSet
    from msdesign.geometry.placement import Placement
    from msdesign.geometry.solids import Boolean, Box, Moved, Sweep, bored

    plate = Box(.012, .002, .0005)
    slot = Box(.008, .0008, plate.length_m)
    offset = Placement(translation_m=(.001, 0., 0.))
    shifted = Boolean("difference", plate, (Moved(slot, offset),))
    coil = Moved(Sweep(Path((Helix(.003, .002, 2, 1),)), .0002), offset)
    parts = {"centered": bored(plate, slot), "shifted": shifted, "coil": coil}
    geometry = ElectrodeSet.local("source", [Electrode(Body(k, s), "v") for k, s in parts.items()])
    with pytest.raises(ValueError, match="tolerance"):
        measurement_targets(geometry, sample_atol_m=0.)
    targets, sampled = measurement_targets(geometry, sample_atol_m=1e-6)
    assert targets == geometry.members[1:] and sampled == {("source", "coil"): 1e-6}


def test_comsol_geometry_projection_matches_demonstration(tmp_path, monkeypatch):
    from msdesign.adapters.comsol.geometry import geometry_batch, projection, verify_geometry
    from msdesign.assemblies.designs.coaxial_oa_tof import coaxial_design
    from msdesign.geometry.placement import Placement
    from msdesign.geometry.solids import Box, SolidMeasure, bored

    device = coaxial_design()
    instrument = device.layout
    front = instrument.instances[0]
    plate, ring, shield, cap = front.electrodes
    # A rectangular port removes exactly one wall thickness, irrespective of cutter overrun.
    outer = shield.body.shape.base
    inner, port = shield.body.shape.tools
    section = outer.width_m*outer.depth_m - inner.width_m*inner.depth_m
    removed = (outer.width_m-inner.width_m)/2 * port.shape.width_m * port.shape.depth_m
    measure = SolidMeasure(shield.body.bounds_m, section*outer.length_m-removed, straight_generators=True)
    measurements = {(front.name, shield.body.name): measure}
    projected = projection(instrument.electrode_geometry, ideal_grids=device.ideal_grids, measurements=measurements)
    parameters, bounds = projected
    count = parameters["bodies"]
    assert count == 12
    assert bounds == pytest.approx((-.032, .032, -.032, .032, -.005, .232))
    assert parameters["b1.shape"] == "Difference"
    assert parameters["b1.0.shape"] == "Block" and parameters["b1.1.rx"] == .004
    assert parameters["b2.count"] == 3 and parameters["b2.2.shape"] == "Block"
    assert parameters["b2.group"] == parameters["b3.group"] != parameters["b1.group"]
    start, depth = parameters["b2.2.x"], parameters["b2.2.h"]
    assert start <= -parameters["b2.0.rx"] and -parameters["b2.1.rx"] <= start+depth < parameters["b2.1.rx"]
    assert parameters["b2.2.angle"] == pytest.approx(120.)
    other = replace(front, name="second", placement=Placement(translation_m=(.05, 0., .1)))
    pair, _ = projection(replace(instrument, instances=(front, other)).electrode_geometry)
    second = f"b{len(front.electrodes)}."
    assert pair["b0.group"] != pair[second+"group"]
    assert pair[second+"label"].startswith("second/") and pair[second+"group_label"].startswith("second/")
    assert pair[second+"x"] == .05 and pair[second+"z"] == pytest.approx(.099)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "comsolcompile.exe").write_bytes(b"fixture")
    (bin_dir / "comsolbatch.exe").write_bytes(b"fixture")
    command = compile_request(bin_dir, identify=fingerprint, version="6.4", source_name="GeometryRun").prepare(tmp_path)
    bytecode = tmp_path/"GeometryRun.class"
    assert Path(command[1]).name == "GeometryRun.java"
    assert ".sol(" not in Path(command[1]).read_text()
    bytecode.write_bytes(b"fixture")
    batch = geometry_batch(bin_dir, bytecode, tmp_path / "build", projected)
    assert "operation=geometry-build" in (batch.cwd / "input.properties").read_text()
    assert batch.model.name == "geometry.mph"
    batch.model.write_bytes(b"fixture")
    reopen = geometry_batch(bin_dir, bytecode, tmp_path / "read", projected, input_model=batch.model, inputs=Inputs())
    assert (reopen.cwd / "input.mph").read_bytes() == batch.model.read_bytes()
    assert "operation=geometry-read" in (reopen.cwd / "input.properties").read_text()
    assert "g0.edge_check=on" in (reopen.cwd / "input.properties").read_text()
    features = {}
    for i in range(count):
        group = parameters[f"b{i}.group"]
        members = [j+1 for j in range(count) if parameters[f"b{j}.group"] == group]
        volume = parameters[f"b{i}.volume"] if i != 1 else 4e-8
        features[f"body{i}"] = dict(name=parameters[f"b{i}.name"], group=group, domain=i+1,
                                    volume_m3=volume, group_domains=members, boundaries=[i+1])
    assert parameters["grids"] == 4 and parameters["g0.group"] == parameters["b1.group"]
    for i in range(parameters["grids"]):
        features[f"grid{i}"] = dict(name=parameters[f"g{i}.name"], group=parameters[f"g{i}.group"],
                                    boundaries=[count+i+1])
    for tag, feature in features.items():
        prefix = tag[0]+tag[4:]+"."
        feature["kernel_bounds_m"] = list(map(float, parameters[prefix+"bounds"].split()))
        feature["edge_bounds_m"] = feature["kernel_bounds_m"].copy()
        if parameters[prefix+"shape"] in ("Cylinder", "Cone", "ECone"):
            feature.update(primitive=parameters[prefix+"shape"],
                           dimensions_m=[parameters[prefix+k] for k in ("rx", "ry", "h")])
        if tag.startswith("grid"):
            feature["area_m2"] = parameters[prefix+"area"]
    report = dict(length_unit="m", domains=count, kernel_bounds_m=bounds, features=features,
                  definition=parameters["definition"])
    assert reopen.result.name == "geometry.json"
    reopen.result.write_text(json.dumps(report))
    verified = verify_geometry(reopen.result, projected)
    assert verified["domains"] == count and verified["bounds_checked"] and not verified["unchecked_volumes"]
    assert verified["bounds_m"] == bounds == verified["kernel_bounds_m"]
    assert len(verified["edge_bounds_m"]) == len(features)
    from msdesign.adapters.comsol.terminal import WallBinding
    instance, electrode = instrument.electrode_geometry.members[0]
    wall = WallBinding.electrode(verified, instance, electrode, tag="hit", action="Freeze")
    assert wall.target == (instance, electrode.body.name)
    assert wall.faces == tuple(sorted(verified["boundaries"][parameters["b0.name"]]))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from research.comsol_particles import run_geometry as study

    class Run(BatchRun):
        def submit(self, op, **options):
            assert not any(options.values())
            if op.kind == "compile":
                return bytecode.parent
            assert op.kind == "prepare"
            work = tmp_path/"native"
            op.prepare(work)
            (work/"geometry.json").write_text(json.dumps(report))
            log = work/"process.log"
            log.write_bytes(b"MSDESIGN_COMSOL_LOAD_NS=32\nMSDESIGN_COMSOL_COMPLETE\n")
            assert not op.observe(work, 0).complete
            log.write_bytes(b"MSDESIGN_COMSOL_COMPLETE\n")
            assert op.observe(work, 0).complete
            op.collect(work)
            return work

    scope = Run(tmp_path).scope("prepare", compile_first=True)
    _, checked = study.run_geometry(scope, bin_dir, "6.4", geometry=instrument.electrode_geometry,
                                    ideal_grids=device.ideal_grids, measurements=measurements, space_bytes=1024)
    assert checked == verified
    assert verified["domain_ids"][parameters["b1.name"]] == 2
    assert verified["boundaries"]["grid/"+parameters["g0.name"]] == (count+1,)
    # A loose grid box can hide inside the assembly. Its own edge limits still have to match.
    grid = features["grid0"]
    before = grid["kernel_bounds_m"][3]
    grid["kernel_bounds_m"][3] += 471e-6
    reopen.result.write_text(json.dumps(report))
    assert verify_geometry(reopen.result, projected) == verified
    grid["edge_bounds_m"][3] += 2e-8
    reopen.result.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="grid0"):
        verify_geometry(reopen.result, projected)
    grid["edge_bounds_m"][3] = grid["kernel_bounds_m"][3] = before
    reopen.result.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="(?i)bounds"):
        shifted = replace(device.ideal_grids[0].plane, center_m=(1e-5,0,.005))
        grids = (replace(device.ideal_grids[0], plane=shifted), *device.ideal_grids[1:])
        verify_geometry(reopen.result, projection(instrument.electrode_geometry, ideal_grids=grids,
                                                  measurements=measurements))
    base = ring.body.shape.base
    altered = bored(base, Box(.004, .004, base.length_m))
    changed = replace(front, electrodes=(plate, replace(ring, body=replace(ring.body, shape=altered)), shield, cap))
    replacement = replace(instrument, instances=(changed, *instrument.instances[1:]))
    with pytest.raises(ValueError, match="volume"):
        verify_geometry(reopen.result, projection(replacement.electrode_geometry, ideal_grids=device.ideal_grids,
                                                  measurements=measurements))
    features["grid0"]["area_m2"] *= 2
    reopen.result.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="(?i)area"):
        verify_geometry(reopen.result, projected)
    features["grid0"]["area_m2"] = parameters["g0.area"]
    features["grid0"]["boundaries"] = [1]
    reopen.result.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="boundary"):
        verify_geometry(reopen.result, projected)
    features["grid0"]["boundaries"] = [count+1]
    features["body1"]["group_domains"] = [1]
    reopen.result.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="potential-group"):
        verify_geometry(reopen.result, projected)
    reopen.result.write_text(json.dumps(report | dict(domains=count-1)))
    with pytest.raises(ValueError, match="domain count"):
        verify_geometry(reopen.result, projected)


def test_plate_research_request_and_verified_staging(tmp_path, monkeypatch):
    from msdesign.adapters.comsol import batch
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from research.comsol_particles import run_plate as study

    executable = tmp_path / "comsolbatch.exe"
    executable.write_bytes(b"fixture")
    (tmp_path / "comsolcompile.exe").write_bytes(b"fixture")
    bytecode = tmp_path / "PlateRun.class"
    bytecode.write_bytes(b"fixture")
    calls = []
    reads = []

    def samples(path, plate, *, left_sweep_v):
        assert not left_sweep_v
        reads.append(path)
        settings = dict(line.split("=", 1) for line in (path.parent/"input.properties").read_text().splitlines())
        field = (plate.left_v - plate.right_v) / plate.gap_m
        return int(settings.get("mesh_level", 7)), 42, [(0., 0., 0., plate.left_v, field, 0., 0.)]

    monkeypatch.setattr(study.comsol_plate, "read_plate", samples)

    class Run(BatchRun):

        def submit(self, op, **options):
            assert not any(options.values())
            if op.kind == "compile":
                return bytecode.parent
            work = tmp_path / str(len(calls))
            command = op.prepare(work)
            assert command[command.index("-np")+1] == str(batch._CORES)
            calls.append((op.kind, op.key, (work / "input.properties").read_text()))
            if op.kind == "solve":
                (work/"batch.log").write_text(f"Using 1 socket with {op.cores} cores in total\n")
                assert ("model", None, ("input.properties", "plate.mph")) in op.collect(work).outputs
                if len(calls) == 1:
                    (work/"input.properties").write_text(calls[-1][2].replace("left_v=87.0", "left_v=99.0"))
                    with pytest.raises(ValueError, match="settings changed"):
                        op.collect(work)
            return work

    run = Run(tmp_path)
    plate = replace(REFERENCE_PLATE, gap_m=.012, left_v=87)
    for spec, mesh in [(plate, 7), (replace(plate, gap_m=.013), 7),
                       (replace(plate, left_v=88), 7), (plate, 8)]:
        study.run_plate(run, tmp_path, "6.4", plate=spec, mesh_level=mesh, space_bytes=1)
    assert len({key for _, key, _ in calls}) == 4
    assert "gap_m=0.012\n" in calls[0][2]
    assert "left_v=87.0\n" in calls[0][2]
    study.run_plate(run, tmp_path, "6.4", plate=replace(plate, left_v=87.), mesh_level=7, space_bytes=1)
    assert calls[-1][1:] == calls[0][1:]
    model = tmp_path / "solved.mph"
    model.write_bytes(b"synthetic model")
    study.run_plate(run, tmp_path, "6.4", plate=plate, input_model=model)
    assert len(reads) == len(calls) == 6
    monkeypatch.setattr(study.comsol_plate, "read_plate", lambda *_, **kw: (7, 42, [(0.,)*7]))
    with pytest.raises(ValueError, match="(?i)exceed tolerance"):
        study.run_plate(run, tmp_path, "6.4", plate=plate, input_model=model)
    assert f"input_identity={run.inputs.identify(model)}\n" in calls[-1][2]
    monkeypatch.setattr(batch, "_CORES", 4)
    monkeypatch.setattr(study.comsol_plate, "read_plate", samples)
    study.run_plate(run, tmp_path, "6.4", plate=plate, mesh_level=7, space_bytes=1)
    assert calls[-1][1] != calls[0][1] and calls[-1][2] == calls[0][2]
    study.run_plate(run, tmp_path, "6.4", plate=plate, input_model=model)
    assert calls[-1][1] == calls[5][1]
    with pytest.raises(ValueError, match="(?i)copy differs from original"):
        plate_run(tmp_path, bytecode, tmp_path / "changed", inputs=Inputs(), input_model=model, input_identity="0" * 64)


def test_protected_model_and_local_save_preference(tmp_path):
    from msdesign.adapters.comsol.batch import _model_request
    binary = tmp_path/"comsolbatch.exe"
    bytecode = tmp_path/"ModelRun.class"
    model = tmp_path/"drive.mph"
    for p in binary, bytecode, model:
        p.write_bytes(b"fixture")
    settings = tmp_path/"input.properties"
    settings.write_text("operation=electrode-solve\n")

    class Managed(Inputs):
        def identify(self, path):
            return path.name

        def production(self, path, identity):
            return "original" if identity == path.name else None

        def stage_copy(self, source, target, *, expected=None):
            assert source == bytecode and expected == self.identify(source)
            target.write_bytes(source.read_bytes())
    def request():
        return _model_request(Managed(), tmp_path, bytecode, "6.4.0.293", input_model=model, space_bytes=None,
                              settings=dict(operation="model-copy", optimize="filesize", input_path="old.mph"))
    op = request()
    assert op.read_only == (model,) and op.growth[0].peak == 0
    work = tmp_path/"save"
    op.prepare(work)
    assert f"input_path={model.as_posix()}" in (work/"input.properties").read_text()
    assert "save.saving.optimize=filesize" in (work/"preferences/comsol.prefs").read_text()
    assert not (work/"input.mph").exists()
    lock = model.with_suffix(".mph.lock")
    lock.touch()
    with pytest.raises(ValueError):
        op.check_inputs()
    lock.write_text("editing")
    assert not request().read_only
    lock.unlink()
    settings.write_text("operation=electrode-solve\ng1.file=external.step\n")
    assert not request().read_only
    model = tmp_path/"design.mph"
    model.write_bytes(b"fixture")
    settings.write_text("operation=design-copy\n")
    with pytest.raises(ValueError, match="design-only"):
        request()


def test_external_plate_evidence_needs_the_actual_copy(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from research.comsol_particles.plate_evidence import audit_pair

    solve, reopen = (tmp_path / name for name in ("solve", "read"))
    solve.mkdir()
    reopen.mkdir()
    model = b"synthetic model"
    (solve / "plate.mph").write_bytes(model)
    digest = hashlib.sha256(model).hexdigest()
    for path in (solve, reopen):
        _plate_file(path/"plate.json", 100, 0)
        mode = "solve" if path == solve else "read"
        evidence = "mesh_level=7" if path == solve else f"input_identity={digest}"
        (path / "input.properties").write_text(f"operation=plate-{mode}\n{evidence}\n")
        trace = ("MSDESIGN_COMSOL_SOLVE_START\nMSDESIGN_COMSOL_SAVED=plate.mph" if path == solve
                 else "MSDESIGN_COMSOL_LOAD_NS=1")
        (path / "process.log").write_text(trace + "\nMSDESIGN_COMSOL_COMPLETE\n")
        (path / "batch.log").write_text("<---- Stationary Solver" if path == solve else "")
    with pytest.raises(FileNotFoundError):
        audit_pair(solve, reopen)
    (reopen / "input.mph").write_bytes(model)
    assert audit_pair(solve, reopen)["solved_model_identity"] == digest
    log = reopen / "process.log"
    original = log.read_text()
    log.write_text("MSDESIGN_COMSOL_LOAD_NS=2\n" + original)
    with pytest.raises(ValueError, match="(?i)launch evidence"):
        audit_pair(solve, reopen)
    log.write_text(original)
    (solve / "plate.mph").write_bytes(b"other model")
    with pytest.raises(ValueError, match="(?i)Copy differs from specified original"):
        audit_pair(solve, reopen)


def test_imported_polyhedron_uses_final_vertices_even_when_kernel_box_is_padded(tmp_path):
    from msdesign.adapters.comsol.geometry import _check_steps, projection, verify_geometry
    from msdesign.adapters.desktop import BoundFiles
    from msdesign.geometry.electrodes import Body, Electrode, ElectrodeSet
    from msdesign.geometry.placement import Placement
    from msdesign.geometry.solids import ConvexPolyhedron

    step = tmp_path / "tip.step"
    step.write_bytes(b"fixture for projection only")
    hull = ConvexPolyhedron([(0,0,0),(.004,0,0),(0,.004,0),(0,0,.004)])
    tip = Body("tip", hull, Placement(translation_m=[.060,0,0]))
    geometry = ElectrodeSet.local("optics", [Electrode(tip, "v")])
    settings, bounds = projection(geometry, placed_steps={("optics","tip"):step})
    bound = BoundFiles(fingerprint)
    assert _check_steps(settings, bound) == {"b0.file": fingerprint(step)}
    step.write_bytes(b"replacement")
    for action in (bound.check, lambda: _check_steps(settings)):
        with pytest.raises(ValueError, match="(?i)changed"):
            action()
    assert settings["b0.edge_check"] == "on" and bounds == (.060,.064,0,.004,0,.004)
    vertices = tip.placement.position(hull.vertices_m)[::-1].tolist()
    item = dict(name=settings["b0.name"], group=settings["b0.group"], domain=1,
                group_domains=[1], boundaries=[1,2,3,4], volume_m3=.004**3/6,
                vertices_m=vertices, edge_bounds_m=bounds)
    report = dict(length_unit="m", domains=1, features={"body0":item}, definition=settings["definition"])
    path = tmp_path/"geometry.json"
    def verify():
        path.write_text(json.dumps(report))
        return verify_geometry(path, (settings,bounds))

    for margin in (2.5e-6, .55e-6, 25e-6):
        padded = tuple(x+(-margin if i%2==0 else margin) for i,x in enumerate(bounds))
        report["kernel_bounds_m"] = item["kernel_bounds_m"] = padded
        checked = verify()
        assert checked["bounds_m"] == bounds and checked["kernel_bounds_m"] == padded
    vertices[-1][1] += 1e-6  # Same six extrema, different vertex.
    with pytest.raises(ValueError, match="(?i)vertex"):
        verify()


def test_status_readback_joins_native_ids_and_never_uses_velocity_as_status(tmp_path):
    from msdesign.adapters.comsol.terminal import WallBinding, read_terminal
    from msdesign.adapters.comsol.terminal import _binding
    from msdesign.analysis.beam.passage import arrival_totals, terminal_counts
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion
    from msdesign.store.codecs.observations import read_observations, write_observations

    high = 2**53+1
    source = ParticleRelease(ion(100, 1), [high, 23, 24, 25], [2,3,4,5], [1e-6]*4,
                             [[0,0,0]]*4, [[1000,0,0]]*4)
    wall = WallBinding("impact", (5,2), "Freeze", "electrode", ("mirror","plate"), absorbing=True)
    bounce = WallBinding("turn", (1,), "Bounce", "wall", ("guide","wall"))
    outlet = WallBinding("exit", (4,), "Stick", "outer", ("domain","x+"))
    escape = WallBinding("sink", (6,7), "Disappear", "outer", ("domain","z+"))
    args = dict(native_ids=[3,2,1,4], epoch_s=1e-6, walls=(wall,bounce,outlet,escape))
    _, binding = _binding(source, **args)
    first = [[i,0,0,0,1000,0,0,fs,0,0,0] for i,fs in enumerate((4,1,2,3),1)]
    last = [[1,*([None]*6),4,2e-6,None,None], [2,0,0,0,-1000,0,0,1,0,2,1e-6],
            [3,.001,0,0,1000,0,0,2,1e-6,1,1e-6], [4,.002,0,0,0,0,0,3,2e-6,3,2e-6]]
    for row in first+last:
        row[9:9] = [source.species.mass_kg, 1]
    path = tmp_path/"terminal.json"
    def read(*cells):
        path.write_text(json.dumps(dict(binding=binding, first_s=0, last_s=3e-6,
                                        frames=[first, last[::-1]], disappear=cells)))
        return read_terminal(path, source, **args)
    obs = read()
    frozen = obs.end_for(high)
    assert frozen.status == "frozen" and frozen.loss == "absorbed" and frozen.last.velocity_m_s[0] == 1000
    assert frozen.stop_s == frozen.last.time_s == 2e-6
    assert obs.end_for(23).boundary.reflected and obs.end_for(23).status == "active"
    assert obs.end_for(24).status == "disappeared" and obs.end_for(24).reason == "unknown"
    assert obs.end_for(24).boundary is obs.end_for(24).loss is None
    assert obs.end_for(25).status == "stuck" and obs.end_for(25).reason == "domain_exit"
    cell = [4,7,1,1]
    for bad in ((cell,cell), ([1,5,1,1],), ([4,8,1,1],), ([4,7,2,1],), ([4,7,1,2],),
                ([4,7,1,16],), ([4,7,1,1.5],)):
        with pytest.raises(ValueError):
            read(*bad)
    obs = read(cell)
    lost = obs.end_for(24)
    assert lost.status == "disappeared" and lost.reason == "domain_exit" and lost.last is None
    assert lost.boundary.target == ("domain","z+") and lost.boundary.time_s == lost.stop_s == 3e-6
    write_observations(tmp_path/"cold", source, obs)
    _, cold = read_observations(tmp_path/"cold", planes=())
    assert cold.ends == obs.ends and not cold.complete
    groups = terminal_counts(cold)
    with pytest.raises(ValueError, match="(?i)Insufficient observation coverage"):
        arrival_totals(source, cold)
    assert sum(g.count for g in groups) == 4 and sum(g.weight for g in groups) == 14
    assert [(g.target,g.weight) for g in groups if g.loss] == [(("mirror","plate"),2)]
    with pytest.raises(ValueError, match="(?i)termination inconsistent"):
        read_terminal(path, source, **dict(args, walls=(bounce,wall,outlet,escape)))
    with pytest.raises(ValueError, match="(?i)duplicate"):
        _binding(source, **dict(args, walls=(wall,replace(bounce, faces=(2,)))))
    with pytest.raises(ValueError, match="(?i)absorption"):
        replace(bounce, absorbing=True)
    first[0][9] = 1.660538782e-25
    with pytest.raises(ValueError, match="(?i)mass"):
        read()
    first[0][9] = source.species.mass_kg
    last[2][11] = 3
    with pytest.raises(ValueError, match="(?i)conflict"):
        read()
    last[2][0] = 1
    with pytest.raises(ValueError, match="pidx"):
        read()


def test_simultaneous_disappearances_share_a_face_without_sharing_ids():
    from msdesign.adapters.comsol.terminal import WallBinding, _disappearances

    wall = WallBinding("sink", (4,), "Disappear", "electrode", ("rod","x-"))
    slots = [49, 48, 1]
    cell = [1,4,3,1,48,49]
    assert _disappearances([cell], slots, [wall]) == {1:1,48:1,49:1}
    with pytest.raises(ValueError):
        _disappearances([[1,4,3,48,49,49]], slots, [wall])


def test_transient_voltage_settings_bind_epoch_and_unique_nodes_without_smoothing():
    from msdesign.adapters.comsol.voltages import voltage_settings
    from msdesign.fields.drive import PulseDrive, RFDrive, Ramp, Sweep, SampledDrive, Segments, StaticDrive
    from msdesign.fields.wiring import DriveTable

    a, b = ("first", "x"), ("second", "x")
    table = DriveTable({a: PulseDrive(8, 2, 3, 1, 2, 2),
                        b: RFDrive(Ramp(1, 2, 0, 8, "cubic"), Sweep(1, 3, 1, 5), waveform="cosine")})
    settings = voltage_settings(table, {b: "pot1", a: "pot2"}, epoch_s=1.)
    assert settings.events_s == (0., 1., 2., 3., 4.)
    assert settings.variables["ms_t"] == "t/1[s]+(1.0)"
    mode = settings.inputs[b]
    assert list(settings.inputs) == [b, a]
    assert list(settings.parameters)[0].startswith(mode+"_")
    assert mode.endswith("_second_x") and settings.inputs[a].endswith("_first_x")
    assert settings.potentials["pot1"] == f"({mode})*1[V]"
    assert settings.parameters[mode+"_stop_hz"] == 5
    with pytest.raises(TypeError):
        settings.parameters[mode+"_stop_hz"] = 6
    assert "cos(" in settings.variables[mode] and "if(t/1[s]<(1.0)" in settings.variables[settings.inputs[a]]
    with pytest.raises(ValueError):
        voltage_settings(table, {a: "pot1", b: "pot1"}, epoch_s=0.)
    sampled = SampledDrive([0, 1], [1, 0], 0, 0, None, "hold", "reject", 1)
    with pytest.raises(ValueError, match="(?i)sample"):
        voltage_settings(table.updated({b: sampled}), {a: "pot1", b: "pot2"}, epoch_s=0.)

    short = Segments((1.,), (sampled, StaticDrive(0)))
    settings = voltage_settings(table.updated({b: short}), {a: "pot1", b: "pot2"},
                                epoch_s=0., window_s=(0., 4.))
    mode = settings.inputs[b]
    assert list(settings.inputs) == [a, b]
    assert settings.tables[mode+"_0_samples"] == ((0., 1.), (1., 0.))
    assert "if(t/1[s]<(1.0)" in settings.variables[mode]
    # A measured RF envelope is only required up to the quench, also inside a segment.
    gated = Segments((2.,), (RFDrive(sampled, 1e6, stop_s=1.), StaticDrive(0)))
    settings = voltage_settings(table.updated({b: gated}), {a: "pot1", b: "pot2"},
                                epoch_s=0., window_s=(0., 4.))
    assert mode+"_0_env_samples" in settings.tables
    repeated = SampledDrive([0, .1, 1], [1, 2, 0], 5, 1, 4, "linear", "zero", 2)
    settings = voltage_settings(table.updated({b: repeated}), {a: "pot1", b: "pot2"}, epoch_s=5.)
    assert settings.variables[mode].count(mode+"_samples(") == 2
    assert "t/1[s]<=(2.0)" in settings.variables[mode]


def test_drive_grid_resolves_steps_and_does_not_merge_physical_events(tmp_path):
    import json
    import numpy as np
    from msdesign.adapters.comsol.drive import _read_arrays, _time_grid
    from msdesign.adapters.comsol.drive_cell import _solve_inputs, cell_result, cell_tracks
    from msdesign.fields.drive import PulseDrive, StaticDrive
    from msdesign.fields.wiring import DriveTable
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion

    with pytest.raises(ValueError, match="(?i)clock"):
        _time_grid(np.array([0., 1.]), (.3, .1+.2), 5., .1)
    with pytest.raises(ValueError, match="(?i)clock"):
        _time_grid(np.array([0., .3, 1.]), (.1+.2,), 0., .1)
    # The left bracket and third generated tick differ by one ulp on the model clock.
    edge = .3 + .1e-7
    guarded = _time_grid(np.array([0., 1.]), (edge,), 5., .1)
    assert edge in guarded and np.all(np.diff(5.+guarded) > 0)
    # A decision made on the first flight cannot rescale the earlier time lattice.
    clock = np.linspace(0., 2e-6, 21)
    before = _time_grid(clock, (), 0., 20e-9)
    after = _time_grid(clock, (875e-9,), 0., 20e-9)
    np.testing.assert_array_equal(before[before < 870e-9], after[after < 870e-9])
    # IP observations take precedence over the four-nanosecond integration grid.
    frames = np.r_[0., np.arange(1, 22)*1e-7, 2.4e-6]
    nodes = _time_grid(frames, (), 0., 4e-9)
    assert np.isin(frames, nodes).all() and np.min(np.diff(nodes)) > 1e-14
    a, b = ("first", "x"), ("second", "x")
    source = ParticleRelease(ion(100, 1), [17], [1.], [5.], [[.002,.002,.004]], [[0.,0.,100.]])
    table = DriveTable({a: StaticDrive(0), b: PulseDrive(100., 5.3, 5.7)})
    settings = _solve_inputs((b,a), table, source, .004, .01, [0., .3, 1.], .1)
    assert settings["field_rescale"] == "off"
    refined = _solve_inputs((b,a), table, source, .004, .01, [0., .3, 1.], .1, max_particle_step_s=.002)
    assert refined == {**settings, "step": .002}
    with pytest.raises(ValueError, match="Particle step"):
        _solve_inputs((b,a), table, source, .004, .01, [0., .3, 1.], .1, max_particle_step_s=.2)
    with pytest.raises(ValueError, match="outer cell"):
        _solve_inputs((b,a), table, source, .004, .004, [0., .3, 1.], .1)
    assert settings["label.plate0"] == b and settings["birth_digest"] == source.birth_digest
    grid = np.fromstring(settings["times"], sep=" ")
    assert np.diff(grid).max() <= .1+1e-14 and min(np.diff(grid)) > 8*np.spacing(5.)
    for edge in (5.3-5., 5.7-5.):
        i = grid.tolist().index(edge)
        np.testing.assert_allclose(np.diff(grid[i-1:i+2]), .1e-7, rtol=1e-8)

    # One representable step before the falling edge is still on the plateau.
    shifted = grid.copy()
    falling = 5.7-5.
    shifted[grid == falling] = np.nextafter(falling, 0.)
    for key in ("time_s", "field_time_s"):
        data = dict(time_s=grid, field_time_s=grid, field=np.zeros((4, len(grid), 3)),
                    track=np.zeros((6, len(grid))))
        data[key] = shifted
        label = "Field" if key == "field_time_s" else "Particle"
        with pytest.raises(ValueError, match=f"{label} clock first differs at index"):
            _read_arrays(data, settings, 3)
    data["time_s"] = data["field_time_s"] = grid
    data["field"][0,0,1] = np.nan
    with pytest.raises(ValueError, match="probe 1, model time 0.0 s"):
        _read_arrays(data, settings, 3)

    # Reuse the retained output on its own. No model or executable present.
    settings["operation"] = "drive-read"
    (tmp_path/"input.properties").write_text("".join(f"{k}={v}\n" for k,v in settings.items()))
    track = np.zeros((11, 1, len(grid)))
    track[0] = track[7] = track[9] = 1.
    track[8] = source.species.mass_kg
    track[1:7, 0] = np.fromstring(settings["birth"], sep=",")[:, None]
    data = dict(time_s=grid.tolist(), field_time_s=grid.tolist(),
                field=np.zeros((4, len(grid), 3)).tolist(), track=track.tolist())
    (tmp_path/"drive.json").write_text(json.dumps(data))
    np.testing.assert_equal(cell_result(tmp_path, source)[0], grid)
    with pytest.raises(ValueError, match="(?i)birth"):
        cell_result(tmp_path, source.shifted(time_s=1.))
    stamps, _, tracks = cell_tracks(tmp_path, source, trial="reopen")
    np.testing.assert_array_equal(stamps, grid+5.)
    assert tracks[0].end.particle_id == 17
    data["track"][3][0][-1] = .01
    (tmp_path/"drive.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outer cell"):
        cell_result(tmp_path, source)


def test_solid_drive_keeps_grouped_electrodes_separate_at_contact(tmp_path, monkeypatch):
    import json
    import numpy as np
    from msdesign.adapters.comsol.drive import _inputs, electrode_result, solve_electrodes
    from msdesign.adapters.comsol.geometry import projection
    from msdesign.fields.drive import StaticDrive
    from msdesign.fields.wiring import DriveTable
    from msdesign.geometry.electrodes import Body, Electrode, ElectrodeSet, IdealGrid
    from msdesign.geometry.placement import Placement
    from msdesign.geometry.shapes import ObservationPlane
    from msdesign.geometry.solids import Box, bored
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion

    geo = ElectrodeSet.local("stage/pair", [
        Electrode(Body(name, Box(.1, .2, .4), Placement(translation_m=[x,0,0])), "u")
        for name, x in [("left", -.55), ("right", .55)]])
    drives = DriveTable({("stage/pair", "u"): StaticDrive(10)})
    src = ParticleRelease(ion(100, 1), [83,17], [1.,1.], [5.,5.], [[0,0,.2]]*2, [[1,0,0],[0,0,0]])
    args = dict(bounds_m=[[-1]*3, [1]*3], mesh_level=5, probes_m=[[0,0,0]], times_s=[0,1], max_step_s=.25)
    cfg = _inputs(geo, drives, src, **args)
    assert cfg["body0"] == cfg["body1"] and cfg["count"] == 1
    assert cfg["label.group0"] == ("stage/pair", "u") and cfg["wall0"] != cfg["wall1"]

    grids = (IdealGrid(ObservationPlane("entrance", (0,0,0), instance="stage/pair", radius_m=.2), "u"),
             IdealGrid(ObservationPlane("exit", (0,0,.4), instance="stage/pair", radius_m=.2), "v"))
    shape, _ = projection(geo, ideal_grids=grids)
    two = DriveTable({("stage/pair", k): StaticDrive(10) for k in ("u", "v")})
    held = _inputs(geo, two, src, **args, shape=shape, ideal_grids=grids)
    assert held["grid0"] == held["body0"] != held["grid1"] and held["count"] == 2
    assert held["label.grid0"] == grids[0].plane.key and held["area.grid1"] == shape["g1.area"]
    for changed in ((), grids[::-1]):
        with pytest.raises(ValueError, match="grids"):
            _inputs(geo, two, src, **args, shape=shape, ideal_grids=changed)
    for mode in (dict(recover_field=True), dict(axial_half_turn=True)):
        with pytest.raises(ValueError, match="jump"):
            _inputs(geo, two, src, **args, ideal_grids=grids, **mode)
    # A full-depth section leaves two insulating ends. A one-sided contact is not a section.
    section = dict(args, bounds_m=[[-1, -.1, -1], [1, .1, 1]])
    assert _inputs(geo, drives, src, **section)["size"] == "2.0,0.2,2.0"
    with pytest.raises(ValueError, match="strictly inside"):
        _inputs(geo, two, src, **section, shape=shape, ideal_grids=grids)
    with pytest.raises(ValueError, match="domain"):
        _inputs(geo, drives, src, **dict(section, bounds_m=[[-1, -.1, -1], [1, .2, 1]]))
    for frames in ([-.01], [1.01], [.6,.5], [.2,.2], [np.nextafter(.25, 1.)]):
        with pytest.raises(ValueError, match="observations|precision"):
            _inputs(geo, drives, src, **args, particle_times_s=frames)
    from msdesign.fields.accuracy import FieldAccuracy, Refinement, Resolution
    from msdesign.geometry.extent import Extent
    center = Extent((-.2,)*3, (.2,)*3)
    target = FieldAccuracy(Resolution.isotropic(.1), (
        Refinement(("stage/pair","gap"), center, Resolution.isotropic(.02)),
        Refinement(("stage/pair","beam"), Extent((0.,)*3, (.3,)*3), Resolution.isotropic(.04))))
    with pytest.raises(ValueError, match="(?i)Choose"):
        _inputs(geo, drives, src, **args, accuracy=target)
    sized = _inputs(geo, drives, src, **dict(args, mesh_level=None), accuracy=target)
    assert sized["mesh_expr"].startswith("min(") and sized["mesh_cell"] == 2/128
    assert sized["mesh_min_cap"] == .02
    assert sized["mesh_regions"].count(";") == 1 and "mesh" not in sized
    assert "0.02[m]" in sized["mesh_expr"] and "0.04[m]" in sized["mesh_expr"]
    # An elongated chamber must cover every interpolation corner even for a tiny slit.
    narrow = FieldAccuracy(Resolution.isotropic(.1), (
        Refinement(("stage/pair","slit"), Extent((0.,)*3, (.001,)*3), Resolution.isotropic(.0001)),))
    long = _inputs(geo, drives, src, **dict(args, bounds_m=[[-2,-1,-1],[2,1,1]], mesh_level=None),
                   accuracy=narrow)
    cell = long["mesh_cell"]
    assert np.prod(np.ceil(np.array([4,2,2])/cell)) <= 129**3
    assert long["mesh_min_cap"] == .0001 and "0.0001[m]" in long["mesh_expr"]
    for axis in "xyz":
        assert f"({-cell}[m]<={axis}&&{axis}<={.001+cell}[m])" in long["mesh_expr"]
    from msdesign.fields.electric import UniformField
    from msdesign.fields.samples import FieldSample, FieldStatus
    magnet = UniformField(FieldSample(FieldStatus.VALID, magnetic_t=(-.12,0,.03)))
    assert _inputs(geo, drives, src, **args, magnetic_field=magnet) == {
        **cfg, "par.ms_bx_T": -.12, "par.ms_by_T": 0., "par.ms_bz_T": .03}
    both = replace(magnet, value=replace(magnet.value, electric_v_m=[0,0,1]))
    with pytest.raises(ValueError, match="(?i)magnetic field"):
        _inputs(geo, drives, src, **args, magnetic_field=both)
    tight = _inputs(geo, drives, src, **args, max_particle_step_s=.05, axial_half_turn=True)
    assert tight == {**cfg, "step": .05, "half_turn": "z"}
    offset = dict(args, bounds_m=[[-1.01, -1, -1], [1]*3])
    assert _inputs(geo, drives, src, **offset, recover_field=True) == {
        **_inputs(geo, drives, src, **offset), "recover": "ppr"}
    assert _inputs(geo, drives, src, **args, max_particle_step_s=.05,
                   axial_half_turn=True, recover_field=True) == tight
    for step in (0., .3):
        with pytest.raises(ValueError, match="(?i)Particle step"):
            _inputs(geo, drives, src, **args, max_particle_step_s=step)
    with pytest.raises(ValueError, match="(?i)domain"):
        _inputs(geo, drives, src, **dict(args, bounds_m=[[-1.01, -1, -1], [1]*3]), axial_half_turn=True)
    with pytest.raises(ValueError, match="(?i)half-turn"):
        _inputs(ElectrodeSet("half", geo.members[:1]), drives, src, **args, axial_half_turn=True)
    split = ElectrodeSet.local("stage/pair", [geo.members[0][1], Electrode(geo.members[1][1].body, "other")])
    equal = DriveTable({("stage/pair", name): StaticDrive(10) for name in ("u", "other")})
    with pytest.raises(ValueError, match="(?i)half-turn"):
        _inputs(split, equal, src, **args, axial_half_turn=True)
    settings = tmp_path/"input.properties"
    settings.write_text("operation=geometry-build\ndefinition=stale\n")
    with pytest.raises(ValueError, match="(?i)solid"):
        solve_electrodes(None, None, None, tmp_path, geo, drives, src, **args)
    with pytest.raises(ValueError, match="(?i)domain"):
        _inputs(geo, drives, src, **dict(args, bounds_m=[[-.5]*3, [.5]*3]))

    from msdesign.adapters.comsol import drive
    settings.write_text("operation=geometry-build\n"+"".join(f"{k}={v}\n" for k,v in shape.items()))
    with monkeypatch.context() as isolated:
        isolated.setattr(drive, "_run_drive", lambda *items: items[3])
        static = {k: args[k] for k in ("bounds_m", "probes_m", "mesh_level")}
        voltages = {("stage/pair", "v"): 0., ("stage/pair", "u"): 1.}
        auxiliary = drive.solve_static(None, None, None, tmp_path, geo, voltages, ideal_grids=grids, **static)
        assert auxiliary["grid0"] == auxiliary["body0"] == "group0"
        assert (auxiliary["group0"], auxiliary["group1"]) == ("1.0[V]", "0.0[V]")
        assert "birth_digest" not in auxiliary and "times" not in auxiliary
        with pytest.raises(ValueError, match="every"):
            drive.solve_static(None, None, None, tmp_path, geo, {}, ideal_grids=grids, **static)
    settings.write_text("operation=electrode-solve\n"+"".join(f"{k}={v}\n" for k,v in cfg.items()))
    shifted = replace(src, time_s=[5., 5.1])
    with pytest.raises(ValueError, match="clock"):
        drive.trace_saved_field(None, None, None, tmp_path, src, shifted)
    times = np.fromstring(cfg["times"], sep=" ")
    data = dict(time_s=times.tolist(), field_time_s=times.tolist(), track=[],
                field=np.zeros((4, len(times), 1)).tolist(), faces=[], mesh_edges_m=[])
    table = tmp_path/"drive.json"
    table.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Missing or locked"):
        drive.saved_field_inputs(tmp_path, src, src)
    plate = Body("plate", bored(Box(.8, .8, .4), Box(.5, .5, .4)))
    installed = ElectrodeSet.local("stage/pair", [Electrode(plate, "u")])
    clear = replace(src, position_m=[[0., 0., 0.], [.25, 0., .2]])
    blocked = replace(src, position_m=[[0., 0., .2], [.3, 0., .2]])
    with pytest.raises(ValueError, match="17 born inside stage/pair/plate"):
        _inputs(installed, two, blocked, **args, ideal_grids=grids)
    original = _inputs(installed, two, src, **args, ideal_grids=grids)
    settings.write_text("operation=electrode-solve\n"+"".join(f"{k}={v}\n" for k,v in original.items()))
    (tmp_path/"drive.mph").touch()
    faster = replace(src, velocity_m_s=2*src.velocity_m_s)
    assert drive.saved_field_inputs(tmp_path, src, faster)[0]["birth_digest"] == faster.birth_digest
    with pytest.raises(ValueError, match="original electrode"):
        drive.saved_field_inputs(tmp_path, src, clear, geometry=installed)
    with pytest.raises(ValueError, match="17 born inside"):
        drive.trace_saved_field(None, None, None, tmp_path, src, blocked, geometry=installed, ideal_grids=grids)
    saved, _ = drive.saved_field_inputs(tmp_path, src, clear, geometry=installed, ideal_grids=grids)
    assert saved["birth_digest"] == clear.birth_digest
    settings.write_text("operation=electrode-solve\n"+"".join(f"{k}={v}\n" for k,v in cfg.items()))
    data["field_time_s"][-1] = float(np.nextafter(times[-1], 0.))
    table.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="clock"):
        drive.saved_field_inputs(tmp_path, src, src)
    log = tmp_path/"batch.log"
    from msdesign.adapters.comsol.batch import _solver_settings
    line = "<---- Time-Dependent Solver 1 in Trace only in stored electrode fields/Solution 3"
    report = "Using 1 socket with 2 cores in total\n"
    log.write_text(report + line)
    _solver_settings(log, 2, True)
    with pytest.raises(ValueError, match="core count"):
        _solver_settings(log, 1, True)
    log.write_text(line)
    with pytest.raises(ValueError, match="core count"):
        _solver_settings(log, 2, True)
    log.write_text(report + line+"\n"+line)
    with pytest.raises(ValueError, match="one particle"):
        _solver_settings(log, 2, True)
    with pytest.raises(ValueError, match="continuation"):
        _solver_settings(log, 2, False, 3)
    run_drive = drive._run_drive
    monkeypatch.setattr(drive, "_run_drive", lambda scope, exe, version, data, model, action, check:
                        (data.get("mesh_solver", data["probes"]), action))
    with pytest.raises(ValueError, match="solver"):
        drive.solve_saved_mesh(None, None, None, tmp_path, src, linear_solver="auto")
    assert drive.solve_saved_mesh(None, None, None, tmp_path, src, linear_solver="pardiso") == (
        "pardiso", "electrode-solve")
    for probes in ([], [[0, 0]], [[0, 1, 0]]):
        with pytest.raises(ValueError, match="probes"):
            drive.read_electrodes(None, None, None, tmp_path, src, probes_m=probes)
    assert drive.read_electrodes(None, None, None, tmp_path, src, probes_m=[[.5, 0, .1]]) == (
        "0.5,0.0,0.1", "electrode-read")
    assert drive.read_electrodes(None, None, None, tmp_path, src) == (cfg["probes"], "electrode-read")
    assert drive.read_stored_field(None, None, None, tmp_path) == (cfg["probes"], "field-read")

    cfg.update(operation="electrode-read")
    settings.write_text("".join(f"{key}={value}\n" for key, value in cfg.items()))
    with pytest.raises(ValueError, match="operation"):
        drive.solve_saved_mesh(None, None, None, tmp_path, src, linear_solver="mumps")
    t = np.fromstring(cfg["times"], sep=" ")
    rows = np.zeros((14, 2, len(t)))
    rows[0], rows[3], rows[4,0] = [[1],[2]], .2, 1.
    rows[1,0], rows[7], rows[9], rows[10] = np.minimum(t, .5), [[2],[1]], src.species.mass_kg, 1.
    rows[8,0], rows[11,0], rows[12,0] = .5, 2, .5
    def read(nfield=4, grids=()):
        field = np.zeros((nfield, len(t), 1))
        field[1] = 50.
        if nfield == 10:
            field[3], field[4], field[6], field[9] = -1882., -23., -1791., -1791.
        data = dict(time_s=t.tolist(), field_time_s=t.tolist(), faces=[[7],[8],[1,2,3,4,5,6],*grids],
                    field=field.tolist(), track=rows.tolist())
        (tmp_path/"drive.json").write_text(json.dumps(data))
        return electrode_result(tmp_path, src)

    from msdesign.tracing.snapshots import SampleStatus, Snapshots
    from msdesign.compute.scan import scan
    a, b, reused = scan((1, 2, 1), lambda _, fresh: read())
    result = a.result
    assert result is reused.result and result is not b.result
    field_only = json.loads((tmp_path/"drive.json").read_bytes())
    del field_only["track"], field_only["time_s"]
    (tmp_path/"drive.json").write_text(json.dumps(field_only))
    saved = drive.stored_field(tmp_path)
    np.testing.assert_array_equal(saved.field_v_m, result.field_v_m)
    np.testing.assert_array_equal(saved.time_s, result.time_s)
    with pytest.raises(KeyError):
        electrode_result(tmp_path, src)
    read()

    from msdesign.compute.flight import extract
    from msdesign.tracing.observations import ObservationPlane
    work = tmp_path/"published"
    work.mkdir()
    for name in ("input.properties", "drive.json"):
        (work/name).write_bytes((tmp_path/name).read_bytes())
    planes = (ObservationPlane("probe", (.2473, 0, 0), normal=(1, 0, 0)),)
    other = electrode_result(tmp_path, src, trial=work.name)
    monkeypatch.setattr(drive, "_run_model", lambda *a, **kw: (work, other))
    _, published = run_drive(None, None, None, cfg, None, "electrode-read", None)
    assert published.tracks is other.tracks and published.work == work
    with monkeypatch.context() as wrong, pytest.raises(ValueError, match="trial"):
        wrong.setattr(drive, "read_trajectories", lambda *a, **kw: other)
        extract(work, src, planes, reader=drive)
    crossing = extract(work, src, planes, reader=drive, tracks=published)
    assert crossing.method == drive.EXTRACTION_METHOD and crossing.origin.trial == work.name
    np.testing.assert_allclose(crossing.time_s, [5.2473])
    with pytest.raises(ValueError, match="bracket"):
        extract(work, src, planes, reader=drive, max_bracket_s=1e-6)
    (work/"drive.json").unlink()
    assert extract(work, src, planes, reader=drive).time_s.tolist() == crossing.time_s.tolist()
    with pytest.raises(ValueError, match="trial"):
        extract(work, src, planes, reader=drive, tracks=other)
    for points in (result.time_s, result.probes_m, result.potential_v, result.field_v_m):
        with pytest.raises(ValueError):
            points.setflags(write=True)
    assert result.force_field_v_m is result.field_v_m
    assert result.recovered_field_v_m is None
    raw = settings.read_bytes()
    settings.write_bytes(raw + b"grids=2\n")
    transparent = read(grids=[[9], [10,11]])
    assert transparent.grid_faces == ((9,), (10,11)) and transparent.walls == result.walls
    for invalid in ([[9]], [[9],[7]], [[9],[]]):
        with pytest.raises(ValueError, match="wall|grid|native IDs"):
            read(grids=invalid)
    settings.write_bytes(raw + b"recover=ppr\n")
    with pytest.raises(ValueError, match="(?i)transient field"):
        read()
    recovered = read(7)
    assert recovered.force_field_v_m is recovered.recovered_field_v_m
    assert not np.array_equal(recovered.force_field_v_m, recovered.field_v_m)
    settings.write_bytes(raw + b"recover=unknown\n")
    with pytest.raises(ValueError, match="field recovery"):
        read(7)
    settings.write_bytes(raw + b"half_turn=z\n")
    with pytest.raises(ValueError, match="(?i)transient field"):
        read()
    # A previous two-array result has no evidence of the pre-projection field.
    with pytest.raises(ValueError, match="(?i)transient field"):
        read(7)
    projected = read(10)
    def frame(solution, stage):
        return solution.readings(0, quantity="electric_v_m", condition="pair", source=stage)
    with pytest.raises(ValueError):
        frame(result, "recovered")
    with pytest.raises(ValueError):
        frame(projected, "integration")
    for stage, field in zip(("raw", "recovered", "force_expression"),
                            (projected.field_v_m, projected.recovered_field_v_m, projected.force_field_v_m)):
        samples = frame(projected, stage)
        assert samples.time_s == projected.time_s[0] and samples.source == stage
        np.testing.assert_array_equal(samples.values, field[0])
    for values, expected in ((projected.field_v_m, [50., 0., -1882.]),
                             (projected.recovered_field_v_m, [-23., 0., -1791.]),
                             (projected.force_field_v_m, [0., 0., -1791.])):
        with pytest.raises(ValueError):
            values.setflags(write=True)
        assert np.all(values == expected)
    settings.write_bytes(raw)
    hit, live = result.tracks
    positions = result.recorded_snapshots([5.5, 6.])
    assert positions.velocity_m_s is None
    assert positions.status[:, 0].tolist() == [SampleStatus.PRESENT, SampleStatus.STOPPED]
    assert positions.unresolved[:, 0].tolist() == [False, True]
    assert (hit.particle_id, hit.end.boundary.target) == (83, ("stage/pair", "right"))
    assert hit.end.complete and hit.time_s[-1] == 5.5 and live.end.stop_s == 6.
    rows[11,0] = rows[12,0] = 0
    with pytest.raises(ValueError, match="(?i)wall"):
        read()
    rows[0,0] = 2
    with pytest.raises(ValueError, match="pidx"):
        read()

    # Native numbers follow release nodes, not the input order or the scientific ID.
    src = replace(src, particle_id=[2**53+1, 2**53], time_s=[5.5, 5.], weight=[2., 4.])
    with pytest.raises(ValueError, match="(?i)observation end"):
        _inputs(geo, drives, src, **dict(args, times_s=[0, .5]))
    with pytest.raises(ValueError, match="(?i)single-species"):
        _inputs(geo, drives, [src, src], **args)
    cfg = _inputs(geo, drives, src, **args)
    assert cfg["release_times"] == "0.0,0.5" and cfg["birth"].count("|") == 1
    settings.write_text("operation=electrode-read\n"+"".join(f"{k}={v}\n" for k,v in cfg.items()))
    t = np.fromstring(cfg["times"], sep=" ")
    rows = np.zeros((14, 2, len(t)))
    rows[0], rows[3], rows[4,1] = [[1],[2]], .2, 1.
    rows[1,1], rows[7], rows[9], rows[10] = t-.5, 1., src.species.mass_kg, 1.
    rows[13,1] = .5
    rows[:,1,t<.5] = np.nan
    late, early = read().tracks
    assert (late.particle_id, early.particle_id) == (2**53+1, 2**53)
    assert (late.time_s[0], early.time_s[0], late.time_s[-1]) == (5.5, 5., 6.)
    # Extra trajectory frames must not duplicate fields or change the experiment epoch.
    fine = _inputs(geo, drives, src, **args, particle_times_s=[.125, .5])
    assert fine["times"] == cfg["times"]
    ft = np.fromstring(fine["particle_times"], sep=" ")
    assert np.array_equal(ft, np.union1d(t, [.125]))
    settings.write_text("operation=electrode-read\n"+"".join(f"{k}={v}\n" for k,v in fine.items()))
    with pytest.raises(ValueError, match="Particle clock"):
        read()
    data = json.loads((tmp_path/"drive.json").read_text())
    data.update(time_s=ft.tolist(), track=rows[:, :, np.searchsorted(t, ft)].tolist())
    (tmp_path/"drive.json").write_text(json.dumps(data))
    fine_result = electrode_result(tmp_path, src)
    assert np.array_equal(fine_result.time_s, 5+t)
    assert np.array_equal(fine_result.tracks[1].time_s, 5+ft)
    assert fine_result.recorded_snapshots([5.125]).time_s[0] == 5.125
    settings.write_text("operation=electrode-read\n"+"".join(f"{k}={v}\n" for k,v in cfg.items()))
    with pytest.raises(ValueError, match="precision"):
        _inputs(geo, drives, replace(src, time_s=[1.e-19, -0.1]), **args)
    # Even though (.41 - .1) + .1 differs by one ulp, every record must share one birth frame.
    shifted = replace(src, time_s=[.41, .1])
    delayed = _inputs(geo, drives, shifted, **args)
    assert delayed["release_times"] == f"0.0,{.41-.1}"
    assert delayed["times"] == _inputs(geo, drives, replace(shifted, time_s=[.1, .1]), **args)["times"]
    assert .41-.1 in np.fromstring(delayed["particle_times"], sep=" ")
    # Native pre-release pidx and final status may already be visible. Motion may not.
    rows[0,1,t<.5] = 2.
    rows[7,1,t<.5] = 1.
    read()
    for col, frame, value, reason in ((1, 0, 0., "before birth"), (10, -1, -1., "mass or charge"),
                                      (7, -1, 4., "disappearance.*"+str(2**53+1)),
                                      (1, np.searchsorted(t, .5), np.nan, str(2**53+1))):
        old = rows[col,1,frame]
        rows[col,1,frame] = value
        with pytest.raises(ValueError, match=reason):
            read()
        rows[col,1,frame] = old
    from msdesign.adapters.gas import ElasticBath
    from msdesign.physics import Species, ATOMIC_MASS_KG
    from msdesign.physics.collisions.rates import Channel
    from msdesign.physics.gas import Gas

    n = Species("N2", 28*ATOMIC_MASS_KG, 0)
    bath = ElasticBath(Gas.ideal(n, 1, 300, (0, 2, 0)), Channel("test", src.species, n, "elastic", 2e-18))
    with pytest.raises(ValueError, match="mean free time"):
        _inputs(geo, drives, src, **args, elastic=bath)
    vacuum = replace(bath, gas=Gas.ideal(n, 0, 300))
    assert _inputs(geo, drives, src, **args, elastic=vacuum)["density"] == 0
    args = dict(args, max_particle_step_s=1e-9)
    gas = _inputs(geo, drives, src, **args, elastic=bath)
    assert (gas["gas_name"], gas["gas_model"]) == ("N2", "test")
    replicate = _inputs(geo, drives, src, **args, elastic=bath, collision_argument=524)
    assert replicate == {**gas, "par.ms_collision_i": 524}
    for model, value in ((None, 1), (bath, -1), (bath, 2**31), (bath, True), (bath, 1.0)):
        with pytest.raises(ValueError, match="(?i)random parameter|integer"):
            _inputs(geo, drives, src, **args, elastic=model, collision_argument=value)
    assert gas["molar"] == pytest.approx(.028) and gas["density"] == bath.gas.density_m3
    assert gas["flow"] == "0.0[m/s],2.0[m/s],0.0[m/s]" and gas["area"] == 2e-18
    from msdesign.fields.gas import AxialGas
    profile = AxialGas("z", (.0055,), (bath.gas, Gas.ideal(n, .2, 300)), "step")
    settings2 = _inputs(geo, drives, src, **args, elastic=replace(bath, gas=profile))
    assert settings2["par.msgasz0_m"] == .0055 and settings2["density"] == "msgasn*1"
    assert settings2["var.msgasn"].startswith("if((z/1[m])<(msgasz0_m-")
    assert "abs(z/1[m])" in settings2["var.msgasn"]
    assert settings2["par.msgasvy0"] == 2 and settings2["par.msgasvy1"] == 0
    tilted = replace(profile, axis=(.6, 0., -.8))
    projected = _inputs(geo, drives, src, **args, elastic=replace(bath, gas=tilted))
    assert tuple(projected[f"par.msgasn{a}"] for a in "xyz") == tilted.normal
    assert projected["par.msgas_s0_m"] == .0055
    expr = projected["var.msgasn"]
    assert expr.startswith("if(((x*msgasnx+y*msgasny+z*msgasnz)/1[m])<(msgas_s0_m-")
    assert "abs(z/1[m])" in expr and "abs(y/1[m])" not in expr
    states = tuple(Gas.ideal(n, p, 300, (0, 0, v)) for p, v in ((12, 850), (6, 600), (1, 300)))
    jet = AxialGas("z", (-.003, 0., .003), states, "linear")
    settings3 = _inputs(geo, drives, src, **args, elastic=replace(bath, gas=jet))
    for key in ("msgasn", "msgasvz"):
        expr = settings3["var."+key]
        assert expr.count("if(") == 3 and f"{key}1-{key}0" in expr and f"{key}2-{key}1" in expr
    assert settings3["flow"].endswith("msgasvz*1[m/s]") and settings3["par.msgasvz2"] == 300
    with pytest.raises(ValueError, match="(?i)incident"):
        _inputs(geo, drives, replace(src, species=ion(40, 1)), **args, elastic=bath)
    saved = settings.read_bytes()
    settings.write_text("operation=electrode-read\n"+"".join(f"{k}={v}\n" for k,v in gas.items()))
    rows = np.vstack((rows, np.zeros_like(rows[:1])))
    rows[-1, 0, -2:] = 2
    measured = read()
    assert measured.tracks is None and [r.counts[-1] for r in measured.collisions] == [0, 2]
    with pytest.raises(ValueError, match="collision"):
        drive.read_trajectories(tmp_path, src, trial=tmp_path.name)
    snapshots = Snapshots.from_motion(measured, [5., 5.5, 6.], velocity_side="recorded")
    with pytest.raises(ValueError, match="(?i)interpolate"):
        Snapshots.from_motion(measured, [5.25], max_gap_s=1.)
    assert snapshots.particle_ids.tolist() == [2**53+1, 2**53]
    assert snapshots.status[0, 0] == SampleStatus.NOT_BORN and snapshots.velocity_side == "recorded"
    np.testing.assert_array_equal(snapshots.velocity_m_s[-1], [[1., 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="(?i)without interpolation"):
        measured.recorded_snapshots([np.nextafter(5.5, 6.)])
    with pytest.raises(ValueError, match="(?i)individual"):
        measured.collisions[1].collision_times_s()
    with pytest.raises(ValueError, match="(?i)gas"):
        _inputs(geo, drives, src, **args, record_collision_times=True)
    clock = _inputs(geo, drives, src, **args, elastic=bath, record_collision_times=True)
    assert clock == {**gas, "collision_clock": "last"}
    without_clock = settings.read_bytes()
    settings.write_bytes(without_clock + b"collision_clock=last\n")
    rows = np.vstack((rows, np.zeros_like(rows[:1])))
    rows[15, 0, -2:] = t[-3]
    early = read().collisions[1]
    assert np.isnan(early.last_collision_s[0]) and early.last_collision_s[-1] == 5.+t[-3]
    with pytest.raises(ValueError, match="(?i)individual"):
        early.collision_times_s()
    rows[14, 0, -2:] = 1
    assert read().collisions[1].collision_times_s().tolist() == [5.+t[-3]]
    rows[15, 0, -1] = t[-1]
    with pytest.raises(ValueError, match="(?i)Collision time"):
        read()
    rows[15, 0, -2:] = t[-4]
    with pytest.raises(ValueError, match="(?i)Collision time"):
        read()
    settings.write_bytes(without_clock)
    rows = rows[:15]
    rows[-1, 0, -2] = 2
    with pytest.raises(ValueError, match="(?i)collision"):
        read()
    rows = rows[:14]
    settings.write_bytes(saved)
    rows[13,1] = .25
    with pytest.raises(ValueError, match="(?i)release time"):
        read()
    rows[13,1] = .5
    rows[1,1,-1] = np.nan
    with pytest.raises(ValueError, match="(?i)after birth"):
        read()


def test_transparent_intervals_bind_every_solver_slot_to_its_release(tmp_path):
    import json
    import numpy as np
    from msdesign.adapters.comsol.drive_cell import _solve_inputs, cell_tracks
    from msdesign.fields.drive import StaticDrive
    from msdesign.fields.wiring import DriveTable
    from msdesign.particles import ParticleRelease
    from msdesign.physics import ion

    keys = [("gap", s) for s in ("start", "grid", "end")]
    table = DriveTable({k: StaticDrive(v) for k, v in zip(keys, [100., 70., 0.])})
    src = ParticleRelease(ion(100, 1), [2**53+1, 21], [1., 3.], [2e-6]*2,
                          [[.002, .002, .003]]*2, [[0., 0., -100.], [0., 0., 100.]])
    def inputs(gaps):
        return _solve_inputs(keys, table, src, .004, gaps, [0., 1e-6], 1e-7, mesh_level=6)
    with pytest.raises(ValueError):
        inputs([.005])
    cfg = dict(inputs((.005, .01)), operation="drive-solve")
    assert cfg["edges"] == "0.0,0.005,0.015" and cfg["mesh"] == 6
    (tmp_path/"input.properties").write_text("".join(f"{k}={v}\n" for k,v in cfg.items()))
    grid = np.fromstring(cfg["times"], sep=" ")
    tr = np.zeros((11, 2, len(grid)))
    tr[0] = [[1], [2]]
    tr[1:4] = src.position_m.T[:, :, None]
    tr[4:7] = src.velocity_m_s.T[:, :, None]
    tr[7] = tr[9] = 1.
    tr[8] = src.species.mass_kg
    def read_rows():
        data = dict(time_s=grid.tolist(), field_time_s=grid.tolist(), track=tr.tolist(),
                    field=np.zeros((4, len(grid), 5)).tolist())
        (tmp_path/"drive.json").write_text(json.dumps(data))
        return cell_tracks(tmp_path, src)[2]
    assert [t.end.particle_id for t in read_rows()] == src.particle_id.tolist()
    for col in (0, 6, 7, 8, 9, 10):
        value = tr[col, 1, 0]
        tr[col, 1, 0] = 0. if value else 1.
        with pytest.raises(ValueError):
            read_rows()
        tr[col, 1, 0] = value
