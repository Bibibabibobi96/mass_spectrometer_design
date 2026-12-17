"""平板求解与重开请求、网格和采样读回。"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict
from functools import partial
from pathlib import Path

from ...fields.plates import Plate
from ...store.assets import asset, fingerprint
from .batch import Batch, _batch, _info, _run_model


def plate_run(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    plate: Plate | None = None,
    mesh_level: int | None = None,
    input_model: Path | str | None = None,
    input_identity: str | None = None,
    fingerprint_model=None,
) -> Batch:
    """mesh_level 构建并求解一次，input_model 在独立路径重开既有解。"""
    settings = _plate_settings(plate, mesh_level, input_model)
    return _batch(bin_dir, bytecode, work, settings=settings, result="plate.csv", input_model=input_model,
                  input_identity=input_identity, fingerprint_model=fingerprint_model)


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


def sample_plate(run, bin_dir, cache, version, *, plate, mesh_level=None, input_model=None, space_bytes=None):
    """Return the published attempt and its native mesh and samples, without assigning tolerances."""
    if type(plate) is not Plate:
        raise ValueError("须指定用于读回核对的平板")
    settings = _plate_settings(plate, mesh_level, input_model)

    def readback(work):
        data = read_plate(work / "plate.csv", plate)
        if mesh_level is not None and data[0] != mesh_level:
            raise ValueError("原生网格等级与请求不符")
        return data

    return _run_model(run, bin_dir, cache, version, kind="solve" if input_model is None else "read",
                      operation=settings["operation"], parameters={**asdict(plate), "mesh_level": mesh_level},
                      build=partial(_batch, settings=settings, result="plate.csv"), readback=readback,
                      input_model=input_model, space_bytes=space_bytes)


def _rows(path: Path | str) -> tuple[tuple[float, ...], ...]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["x_m", "y_m", "z_m", "potential_v", "ex_v_m", "ey_v_m", "ez_v_m"]:
            raise ValueError("平行板结果列或量纲错误。")
        rows = tuple(tuple(map(float, row)) for row in reader)
    if len(rows) != 3 or any(len(row) != 7 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError("平行板结果须有三个有效内点。")
    return rows


def read_plate(path: Path | str, plate: Plate):
    """核对求解设置，返回网格等级、四面体数和有序内点。"""
    path = Path(path)
    info = _info(path.with_name("plate-info.csv"))
    bounds = tuple(float(info[key]) for key in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"))
    expected_bounds = (0, plate.gap_m, 0, plate.width_m, 0, plate.width_m)
    if info["length_unit"] != "m" or any(
        not math.isclose(got, expected, rel_tol=0, abs_tol=1e-10)
        for got, expected in zip(bounds, expected_bounds, strict=True)
    ):
        raise ValueError("平行板几何或几何单位不相符。")
    if min(int(info["left_face"]), int(info["right_face"])) <= 0 or info["left_face"] == info["right_face"]:
        raise ValueError("正负两端必须使用不同有效边界。")
    if (float(info["left_v"]), float(info["right_v"])) != (plate.left_v, plate.right_v):
        raise ValueError("平行板端电压或参考零点不相符。")
    rows = _rows(path)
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
    elements = int(info["tetrahedra"])
    if elements <= 0:
        raise ValueError("平行板四面体网格为空。")
    mesh_level = int(info["mesh_level"])
    if not 1 <= mesh_level <= 9:
        raise ValueError("原生平行板网格等级无效。")
    return mesh_level, elements, rows


def read_plate_pair(solve, reopen, plate):
    """Check independent solve and cold-read evidence without reopening managed models."""
    solve, reopen = Path(solve).resolve(), Path(reopen).resolve()
    if solve == reopen:
        raise ValueError("求解与重开须为不同试次")
    for directory, starts, mode in ((solve, 1, "plate-solve"), (reopen, 0, "plate-read")):
        trace = (directory / "process.log").read_text().splitlines()
        lines = (directory / "input.properties").read_text().splitlines()
        settings = dict(line.split("=", 1) for line in lines)
        if (len(settings) != len(lines) or settings.get("operation") != mode
                or trace.count("MSDESIGN_COMSOL_SOLVE_START") != starts
                or trace.count("MSDESIGN_COMSOL_COMPLETE") != 1
                or sum(line.startswith("MSDESIGN_COMSOL_LOAD_NS=") for line in trace) != 1-starts):
            raise ValueError(f"COMSOL 操作或启动证据不符 {directory}")
        if (directory / "batch.log").read_text().count("<---- Stationary Solver") != starts:
            raise ValueError(f"稳态求解次数不符 {directory}")
        if starts:
            mesh_level = int(settings["mesh_level"])
            for name, value in asdict(plate).items():
                if name in settings and float(settings[name]) != value:
                    raise ValueError(f"平板输入与指定工况不符 {name}")

    receipt = settings.get("input_identity")
    if receipt and receipt.startswith("managed:"):
        if solve.parent != reopen.parent:
            raise ValueError("受管求解与重开须属于同一批次")
        asset(solve.parent, solve.name, kind="solve")
        asset(reopen.parent, reopen.name, kind="read")
        model = f"managed:{solve.name}/plate.mph"
    else:
        model = fingerprint(solve / "plate.mph")
        if receipt is None:
            receipt = fingerprint(reopen / "input.mph")
    if receipt != model:
        raise ValueError("The cold-read input is not the solved model.")
    if any((solve / name).read_bytes() != (reopen / name).read_bytes()
           for name in ("plate.csv", "plate-info.csv")):
        raise ValueError("重开采样或网格与求解结果不符")
    data = read_plate(solve / "plate.csv", plate)
    if data[0] != mesh_level:
        raise ValueError("保存的网格等级与求解输入不符")
    return model, data
