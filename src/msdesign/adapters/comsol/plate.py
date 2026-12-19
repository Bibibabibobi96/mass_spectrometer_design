"""平板求解与重开请求、网格和采样读回。"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from functools import partial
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
    """mesh_level 构建并求解一次，input_model 在独立路径重开既有解。"""
    settings = _plate_settings(plate, mesh_level, input_model)
    return _batch(bin_dir, bytecode, work, settings=settings, input_model=input_model,
                  input_identity=input_identity, inputs=inputs)


def _plate_settings(plate, mesh_level, input_model):
    if (mesh_level is None) == (input_model is None):
        raise ValueError("须指定网格等级或已解 MPH，二选一。")
    settings: dict[str, str | int | float] = {"operation": "plate-read"}
    if mesh_level is not None:
        if type(plate) is not Plate:
            raise ValueError("平板求解须指定尺寸与电压")
        if type(mesh_level) is not int or not 1 <= mesh_level <= 9:
            raise ValueError("COMSOL 自动网格等级须为 1 至 9。")
        settings = {
            "operation": "plate-solve",
            "mesh_level": mesh_level,
            "gap_m": plate.gap_m,
            "width_m": plate.width_m,
            "left_v": plate.left_v,
            "right_v": plate.right_v,
        }
    return settings


def sample_plate(scope, bin_dir, version, *, plate, mesh_level=None, input_model=None, space_bytes=None):
    """Return the published attempt and its native mesh and samples, without assigning tolerances."""
    if type(plate) is not Plate:
        raise ValueError("须指定用于读回核对的平板")
    settings = _plate_settings(plate, mesh_level, input_model)

    def readback(work):
        data = read_plate(work / "plate.json", plate)
        if mesh_level is not None and data[0] != mesh_level:
            raise ValueError("原生网格等级与请求不符")
        return data

    return _run_model(scope, bin_dir, version, operation=settings["operation"], parameters={**asdict(plate), "mesh_level": mesh_level},
                      build=partial(_batch, settings=settings), readback=readback,
                      input_model=input_model, space_bytes=space_bytes, source_name="PlateRun")


def read_plate(path: Path | str, plate: Plate):
    """核对求解设置，返回网格等级、四面体数和有序内点。"""
    path = Path(path)
    info = json.loads(path.read_text(encoding="utf-8"))
    bounds = info["bounds_m"]
    expected_bounds = (0, plate.gap_m, 0, plate.width_m, 0, plate.width_m)
    if info["length_unit"] != "m" or any(
        not math.isclose(got, expected, rel_tol=0, abs_tol=1e-10)
        for got, expected in zip(bounds, expected_bounds, strict=True)
    ):
        raise ValueError("平行板几何或几何单位不相符。")
    if min(integer(info["left_face"]), integer(info["right_face"])) <= 0 or info["left_face"] == info["right_face"]:
        raise ValueError("正负两端必须使用不同有效边界。")
    if (real64(info["left_v"]), real64(info["right_v"])) != (plate.left_v, plate.right_v):
        raise ValueError("平行板端电压或参考零点不相符。")
    rows = tuple(tuple(map(real64, row)) for row in info["xyz_m_V_Exyz_V_m"])
    if len(rows) != 3 or any(len(row) != 7 for row in rows):
        raise ValueError("平行板结果须有三个有效内点。")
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
            raise ValueError("平行板内点位置不相符。")
    elements = integer(info["tetrahedra"])
    if elements <= 0:
        raise ValueError("平行板四面体网格为空。")
    mesh_level = integer(info["mesh_level"])
    if not 1 <= mesh_level <= 9:
        raise ValueError("原生平行板网格等级无效。")
    return mesh_level, elements, rows


def read_plate_pair(solve, reopen, plate, *, verify_copy):
    """Check independent solve and cold-read evidence without reopening managed models."""
    solve, reopen = Path(solve).resolve(), Path(reopen).resolve()
    if solve == reopen:
        raise ValueError("求解与重开须为不同试次")
    for directory, starts, mode in ((solve, 1, "plate-solve"), (reopen, 0, "plate-read")):
        settings = _settings(directory, mode)
        proof = _observe(directory, 0, operation=mode)
        if not proof.complete or proof.starts != starts:
            raise ValueError(f"COMSOL 操作或启动证据不符 {directory}")
        if (directory / "batch.log").read_text().count("<---- Stationary Solver") != starts:
            raise ValueError(f"稳态求解次数不符 {directory}")
        if starts:
            mesh_level = int(settings["mesh_level"])
            for name, value in asdict(plate).items():
                if name in settings and float(settings[name]) != value:
                    raise ValueError(f"平板输入与指定工况不符 {name}")

    model = verify_copy(solve/"plate.mph", reopen/"input.mph", settings.get("input_identity"),
                        producer="solve", consumer="read")
    if (solve/"plate.json").read_bytes() != (reopen/"plate.json").read_bytes():
        raise ValueError("重开采样或网格与求解结果不符")
    data = read_plate(solve / "plate.json", plate)
    if data[0] != mesh_level:
        raise ValueError("保存的网格等级与求解输入不符")
    return model, data
