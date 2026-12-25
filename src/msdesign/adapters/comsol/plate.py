"""Plate solve, reopen, mesh and probe readback."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from ...fields.plates import Plate
from ...physics.quantities import integer, real64
from .batch import Batch, _batch, _observe, _run_model, _settings


def plate_run(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    plate: Plate | None = None,
    mesh_level: int | None = None,
    input_model: Path | str | None = None,
    input_identity: str | None = None,
    inputs=None,
) -> Batch:
    """Solve once with mesh_level or reopen input_model separately."""
    settings = _plate_settings(plate, mesh_level, input_model)
    return _batch(bin_dir, bytecode, work, settings=settings, input_model=input_model,
                  input_identity=input_identity, inputs=inputs)


def _plate_settings(plate, mesh_level, input_model):
    if (mesh_level is None) == (input_model is None):
        raise ValueError("Specify mesh level or solved MPH exclusively")
    settings: dict[str, str | int | float] = {"operation": "plate-read"}
    if mesh_level is not None:
        if type(plate) is not Plate:
            raise ValueError("Plate solve requires dimensions and voltage")
        if type(mesh_level) is not int or not 1 <= mesh_level <= 9:
            raise ValueError("COMSOL mesh level must be 1 through 9")
        settings = {
            "operation": "plate-solve",
            "mesh_level": mesh_level,
            "gap_m": plate.gap_m,
            "width_m": plate.width_m,
            "left_v": plate.left_v,
            "right_v": plate.right_v,
        }
    return settings


def sample_plate(scope, bin_dir, version, *, plate, mesh_level=None, input_model=None, space_bytes=None,
                 left_sweep_v=()):
    """Return the published attempt and its native mesh and samples, without assigning tolerances."""
    if type(plate) is not Plate:
        raise ValueError("Specify plates for readback")
    settings = _plate_settings(plate, mesh_level, input_model)
    levels = tuple(map(real64, left_sweep_v))
    if levels:
        if len(set(levels)) != len(levels) or len(levels) < 2 or levels[0] != plate.left_v:
            raise ValueError("Sweep distinct left plate voltages starting at the reference")
        settings["left_sweep_v"] = " ".join(map(str, levels))

    def readback(work):
        data = read_plate(work / "plate.json", plate, left_sweep_v=levels)
        if mesh_level is not None and data[0] != mesh_level:
            raise ValueError("Native mesh level mismatch")
        return data

    return _run_model(scope, bin_dir, version, settings=settings, readback=readback,
                      parameters={**asdict(plate), "mesh_level": mesh_level, "left_sweep_v": levels},
                      input_model=input_model, space_bytes=space_bytes, source_name="PlateRun")


def read_plate(path: Path | str, plate: Plate, *, left_sweep_v=()):
    """Check settings and return mesh level, tetrahedron count and ordered interior probes."""
    path = Path(path)
    info = json.loads(path.read_text(encoding="utf-8"))
    bounds = info["bounds_m"]
    expected_bounds = (0, plate.gap_m, 0, plate.width_m, 0, plate.width_m)
    if info["length_unit"] != "m" or any(
        not math.isclose(got, expected, rel_tol=0, abs_tol=1e-10)
        for got, expected in zip(bounds, expected_bounds, strict=True)
    ):
        raise ValueError("Plate geometry or units mismatch")
    if min(integer(info["left_face"]), integer(info["right_face"])) <= 0 or info["left_face"] == info["right_face"]:
        raise ValueError("Positive and negative boundaries must be valid and distinct")
    if (real64(info["left_v"]), real64(info["right_v"])) != (plate.left_v, plate.right_v):
        raise ValueError("Plate voltage or reference mismatch")
    rows = tuple(tuple(map(real64, row)) for row in info["xyz_m_V_Exyz_V_m"])
    if len(rows) != 3 or any(len(row) != 7 for row in rows):
        raise ValueError("Expected three valid interior probes")
    for (x, y, z, *_), fractions in zip(
        rows, ((0.2, 0.3, 0.7), (0.5, 0.5, 0.5), (0.8, 0.7, 0.3)), strict=True
    ):
        if any(
            not math.isclose(got, expected, rel_tol=0, abs_tol=1e-12)
            for got, expected in zip(
                (x, y, z), (fractions[0] * plate.gap_m, fractions[1] * plate.width_m,
                            fractions[2] * plate.width_m), strict=True
            )
        ):
            raise ValueError("Interior plate probe location mismatch")
    elements = integer(info["tetrahedra"])
    if elements <= 0:
        raise ValueError("Empty plate tetrahedral mesh")
    mesh_level = integer(info["mesh_level"])
    if not 1 <= mesh_level <= 9:
        raise ValueError("Invalid native plate mesh level")
    levels = tuple(left_sweep_v)
    if tuple(info.get("left_sweep_v", ())) != levels or bool(levels) != ("samples" in info):
        raise ValueError("Missing or reordered plate sweep")
    if levels:
        data = info["samples"]
        if (len(data) != 4 or any(len(col) != len(levels) or any(len(x) != 3 for x in col) for col in data)):
            raise ValueError("Incomplete field for plate sweep")
        cases = tuple((v, tuple(row[:3]+tuple(real64(col[j][i]) for col in data)
                                for i, row in enumerate(rows))) for j, v in enumerate(levels))
        if cases[0][1] != rows:
            raise ValueError("Plate sweep reference mismatch")
        return mesh_level, elements, cases
    return mesh_level, elements, rows


def read_plate_pair(solve, reopen, plate, *, verify_copy):
    """Check independent solve and cold-read evidence without reopening managed models."""
    solve, reopen = Path(solve).resolve(), Path(reopen).resolve()
    if solve == reopen:
        raise ValueError("Solve and reopen require distinct trials")
    for directory, starts, mode in ((solve, 1, "plate-solve"), (reopen, 0, "plate-read")):
        settings = _settings(directory, mode)
        proof = _observe(directory, 0, operation=mode)
        if not proof.complete or proof.starts != starts:
            raise ValueError(f"COMSOL operation or launch evidence mismatch {directory}")
        if (directory / "batch.log").read_text().count("<---- Stationary Solver") != starts:
            raise ValueError(f"Stationary solve count mismatch {directory}")
        if starts:
            mesh_level = int(settings["mesh_level"])
            for name, value in asdict(plate).items():
                if name in settings and float(settings[name]) != value:
                    raise ValueError(f"Plate input mismatch {name}")

    model = solve/"plate.mph"
    if "input_path" in settings and settings["input_path"] != model.as_posix():
        raise ValueError("Model differs from protected input")
    model = verify_copy(model, reopen/"input.mph", settings.get("input_identity"),
                        direct="input_path" in settings,
                        producer="solve", consumer="read")
    if (solve/"plate.json").read_bytes() != (reopen/"plate.json").read_bytes():
        raise ValueError("Reopened samples or mesh differ from solution")
    data = read_plate(solve / "plate.json", plate)
    if data[0] != mesh_level:
        raise ValueError("Saved mesh level differs from input")
    return model, data
