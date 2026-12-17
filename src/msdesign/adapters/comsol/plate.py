"""平板求解与重开请求、网格和采样读回。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from ...fields.plates import Plate
from .batch import Batch, _batch, _info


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
    return _batch(
        bin_dir, bytecode, work, settings=settings, result="plate.csv", input_model=input_model,
        input_identity=input_identity, fingerprint_model=fingerprint_model,
    )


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
