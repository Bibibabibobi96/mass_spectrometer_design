"""平板求解与重开请求，以及对解析解的核对。"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from .batch import Batch, _batch, _info


@dataclass(frozen=True)
class Plate:
    """SI 边界值题。侧壁绝缘，板间位置沿 x 增大。"""

    gap_m: float = 0.01
    width_m: float = 0.02
    left_v: float = 100.0
    right_v: float = 0.0

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.gap_m, self.width_m, self.left_v, self.right_v))):
            raise ValueError("平行板参数须为有限数。")
        if min(self.gap_m, self.width_m) <= 0:
            raise ValueError("平行板尺寸须为正。")


@dataclass(frozen=True)
class PlateCheck:
    mesh_level: int
    tetrahedra: int
    max_potential_error_v: float
    max_field_error_v_m: float


def plate_run(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    plate: Plate = Plate(),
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


def read_plate(path: Path | str) -> tuple[tuple[float, ...], ...]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["x_m", "y_m", "z_m", "potential_v", "ex_v_m", "ey_v_m", "ez_v_m"]:
            raise ValueError("平行板结果列或量纲错误。")
        rows = tuple(tuple(map(float, row)) for row in reader)
    if len(rows) != 3 or any(len(row) != 7 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError("平行板结果须有三个有效内点。")
    return rows


def verify_plate(
    path: Path | str,
    plate: Plate = Plate(),
    *,
    potential_atol_v: float = 1e-8,
    field_atol_v_m: float = 1e-5,
) -> PlateCheck:
    """比较独立一维解析解。允差预留浮点求解及网格导数误差。"""
    if not all(math.isfinite(value) and value >= 0 for value in (potential_atol_v, field_atol_v_m)):
        raise ValueError("平行板允差须为有限非负数。")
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
    max_potential_error = 0.0
    max_field_error = 0.0
    expected_ex = (plate.left_v - plate.right_v) / plate.gap_m
    for (x, y, z, v, ex, ey, ez), fractions in zip(
        read_plate(path), ((0.2, 0.3, 0.7), (0.5, 0.5, 0.5), (0.8, 0.7, 0.3)), strict=True
    ):
        if any(
            not math.isclose(got, expected, rel_tol=0, abs_tol=1e-12)
            for got, expected in zip(
                (x, y, z), (fractions[0] * plate.gap_m, fractions[1] * plate.width_m,
                            fractions[2] * plate.width_m), strict=True
            )
        ):
            raise ValueError("平行板内点位置不相符。")
        max_potential_error = max(max_potential_error, abs(v - (plate.left_v - expected_ex * x)))
        max_field_error = max(max_field_error, abs(ex - expected_ex), abs(ey), abs(ez))
    if max_potential_error > potential_atol_v or max_field_error > field_atol_v_m:
        raise ValueError(f"平行板偏差超差：电势 {max_potential_error:g} V，场 {max_field_error:g} V/m。")
    elements = int(info["tetrahedra"])
    if elements <= 0:
        raise ValueError("平行板四面体网格为空。")
    mesh_level = int(info["mesh_level"])
    if not 1 <= mesh_level <= 9:
        raise ValueError("原生平行板网格等级无效。")
    return PlateCheck(mesh_level, elements, max_potential_error, max_field_error)
