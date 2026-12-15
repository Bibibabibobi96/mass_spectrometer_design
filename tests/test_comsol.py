import csv
from pathlib import Path

import pytest

from msdesign.adapters.comsol import (
    Plate,
    compile_command,
    particle_read,
    plate_run,
    read_particles,
    verify_plate,
)


def test_compile_reuse_and_read_only_staging(tmp_path):
    bin_dir = tmp_path / "COMSOL bin"
    bin_dir.mkdir()
    (bin_dir / "comsolcompile.exe").touch()
    (bin_dir / "comsolbatch.exe").touch()
    bytecode, command = compile_command(bin_dir, tmp_path / "cache", version="6.4.0-test")
    assert command is not None
    assert Path(command[1]).read_text(encoding="utf-8").startswith("import com.comsol")
    bytecode.write_bytes(b"fixture")
    assert compile_command(bin_dir, tmp_path / "cache", version="6.4.0-test") == (bytecode, None)
    next_bytecode, _ = compile_command(bin_dir, tmp_path / "cache", version="6.4.1-test")
    assert next_bytecode != bytecode

    solved = tmp_path / "prior.mph"
    solved.write_bytes(b"original")
    work = tmp_path / "read"
    work.mkdir()
    plan = particle_read(bin_dir, bytecode, work, input_model=solved,
                         solution="sol2", dataset="pdset1", physics_id="cpt")
    assert plan.cwd / "batch.log" == plan.log
    assert plan.argv[plan.argv.index("-tmpdir") + 1] == str(plan.cwd)
    preferences = Path(plan.argv[plan.argv.index("-prefsdir") + 1])
    assert preferences.parent == plan.cwd
    assert (preferences / "comsol.prefs").read_text() == "security.external.filepermission=full\n"
    assert plan.model is None
    assert (plan.cwd / "input.mph").read_bytes() == b"original"
    (plan.cwd / "input.mph").write_bytes(b"modified")
    assert solved.read_bytes() == b"original"

    run = plate_run(bin_dir, bytecode, tmp_path / "plate", mesh_level=7)
    assert run.model == run.cwd / "plate.mph"
    assert "-study" not in run.argv
    assert "operation=plate-solve" in (run.cwd / "input.properties").read_text()
    reader = plate_run(bin_dir, bytecode, tmp_path / "plate-read", input_model=solved)
    assert "operation=plate-read" in (reader.cwd / "input.properties").read_text()
    assert reader.model is None


def test_plate_field_sign_and_reference(tmp_path):
    path = tmp_path / "plate.csv"
    (tmp_path / "plate-info.csv").write_text(
        "length_unit,xmin,xmax,ymin,ymax,zmin,zmax,left_face,right_face,tetrahedra,mesh_level,left_v,right_v\n"
        "m,0,0.01,0,0.02,0,0.02,1,6,40,7,0,100\n"
    )
    header = "x_m,y_m,z_m,potential_v,ex_v_m,ey_v_m,ez_v_m\n"
    rows = (
        "0.002,0.006,0.014,20,-10000,0,0\n"
        "0.005,0.01,0.01,50,-10000,0,0\n"
        "0.008,0.014,0.006,80,-10000,0,0\n"
    )
    path.write_text(header + rows)
    check = verify_plate(path, Plate(left_v=0, right_v=100))
    assert check.max_field_error_v_m == 0
    assert check.max_potential_error_v == 0
    path.write_text(header + rows.replace("-10000", "10000"))
    with pytest.raises(ValueError, match="超差"):
        verify_plate(path, Plate(left_v=0, right_v=100))


def test_particle_windows_deduplicate_and_reject_mismatch(tmp_path):
    path = tmp_path / "particles.csv"
    (tmp_path / "particles-info.csv").write_text("time_rows,particle_slots,window_samples\n3,2,2\n")
    header = [
        "window", "solution_index", "time_s", "slot", "particle_id",
        "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s",
    ]
    rows = [
        [window, index, index * 1e-6, slot, identity, 0, 0, index * 1e-3, 0, 0, 1000]
        for window, index in ((0, 1), (0, 2), (1, 2), (1, 3))
        for slot, identity in ((0, 71), (1, 19))
    ]
    with path.open("w", newline="") as file:
        csv.writer(file).writerows([header, *rows])
    observations = list(read_particles(path))
    assert [row.solution_index for row in observations] == [1, 1, 2, 2, 3, 3]
    assert [row.particle_id for row in observations] == [71, 19] * 3

    rows[5][7] = "NaN"
    with path.open("w", newline="") as file:
        csv.writer(file).writerows([header, *rows])
    with pytest.raises(ValueError, match="跨窗"):
        list(read_particles(path))
