"""以 COMSOL Java Batch 准备独立运行，离线核对原生提取结果。"""

from __future__ import annotations

import csv
import hashlib
import json
from ...execution import fingerprint
from ...store.assets import identity
import math
import re
import shutil
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class Batch:
    argv: tuple[str, ...]
    cwd: Path
    result: Path
    log: Path
    model: Path | None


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


@dataclass(frozen=True)
class ParticleState:
    solution_index: int
    time_s: float
    slot: int
    particle_id: int | None
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]


def compile_command(
    bin_dir: Path | str, cache_root: Path | str, *, version: str,
    source_name: str = "ModelRun",
) -> tuple[Path, tuple[str, ...] | None]:
    """按源、安装版本和编译器复用；没有缓存时返回 COMSOL 编译命令。"""
    compiler = (Path(bin_dir) / "comsolcompile.exe").resolve(strict=True)
    if source_name not in {"ModelRun", "GeometryRun"}:
        raise ValueError("未知 COMSOL Java 入口。")
    source = files(__package__).joinpath(f"{source_name}.java").read_bytes()
    signature = hashlib.sha256(source)
    signature.update(f"{version}\n{compiler}\n{fingerprint(compiler)}".encode())
    directory = Path(cache_root).resolve() / signature.hexdigest()[:20]
    directory.mkdir(parents=True, exist_ok=True)
    java = directory / f"{source_name}.java"
    bytecode = directory / f"{source_name}.class"
    if java.exists() and java.read_bytes() != source:
        raise ValueError(f"编译缓存源码已改变：{java}")
    if not java.exists():
        java.write_bytes(source)
    if bytecode.is_file() and bytecode.stat().st_size:
        return bytecode, None
    return bytecode, (str(compiler), str(java))


def compiled_class(run, bin_dir, cache, version, source_name="ModelRun"):
    """在同一执行索引下复用本机版本的 Java 类。"""
    bytecode,command = compile_command(bin_dir,cache,version=version,source_name=source_name)
    if command:
        def verify(_):
            if not bytecode.is_file() or bytecode.stat().st_size==0:
                raise ValueError("COMSOL 编译未产生可用类")
        run.native("compile",bytecode.parent.name,lambda _:command,validate=verify)
        if not bytecode.exists():
            raise FileNotFoundError(bytecode)
    return bytecode


def batch_key(bin_dir, bytecode, version, operation, parameters, *, input_identity=None):
    executable = (Path(bin_dir) / "comsolbatch.exe").resolve(strict=True)
    parts = (operation, version, fingerprint(bytecode),
             (str(executable), fingerprint(executable)),
             parameters, input_identity)
    return hashlib.sha256(json.dumps(parts,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _batch(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    settings: dict[str, str | int | float],
    result: str,
    input_model: Path | str | None,
    input_identity: str | None = None,
    fingerprint_model=None,
) -> Batch:
    executable = (Path(bin_dir) / "comsolbatch.exe").resolve(strict=True)
    bytecode = Path(bytecode).resolve(strict=True)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise FileExistsError(f"COMSOL 工作目录须为空：{work}")
    if input_model is not None:
        source = Path(input_model).resolve(strict=True)
        before = identity(source)
        if input_identity is None or input_identity.startswith("managed:"):
            if input_identity is not None and (
                fingerprint_model is None or fingerprint_model(source) != input_identity
            ):
                raise ValueError("COMSOL managed model differs from the requested model.")
            shutil.copyfile(source, work / "input.mph")
        else:
            digest = hashlib.sha256()
            with source.open("rb") as incoming, (work / "input.mph").open("xb") as staged:
                while chunk := incoming.read(1024 * 1024):
                    digest.update(chunk)
                    staged.write(chunk)
            if digest.hexdigest() != input_identity:
                raise ValueError("COMSOL staged model differs from the requested model.")
        if identity(source) != before:
            raise ValueError("COMSOL source model changed while staging.")
        if input_identity is not None:
            settings = {**settings, "input_identity": input_identity}
    (work / "input.properties").write_text(
        "".join(f"{key}={value}\n" for key, value in settings.items()),
        encoding="ascii",
    )
    # 仅本进程的可信模型类需要文件访问权。应用程序和用户设置留在原位置。
    preferences = work / "preferences"
    preferences.mkdir()
    (preferences / "comsol.prefs").write_text("security.external.filepermission=full\n", encoding="ascii")
    log = work / "batch.log"
    argv = (
        str(executable), "-np", "2", "-autosave", "off", "-tmpdir", str(work),
        "-prefsdir", str(preferences), "-migrateprefs", "off", "-inputfile", str(bytecode),
        "-outputfile", str(work / "batch-output.mph"), "-batchlog", str(log),
    )
    model_name = {"plate-solve": "plate.mph", "geometry-build": "geometry.mph"}.get(settings["operation"])
    model = work / model_name if model_name else None
    return Batch(argv, work, work / result, log, model)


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


def particle_read(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    input_model: Path | str,
    solution: str,
    dataset: str,
    physics_id: str,
    window: int = 256,
    stored_blocks: bool = False,
    input_identity: str | None = None,
    fingerprint_model=None,
) -> Batch:
    """读取固定释放顺序的三维粒子。stored_blocks 仅适用于已核对的 6.4 单粒子场分块布局，window 必须等于原生块长。"""
    if type(window) is not int or window < 2:
        raise ValueError("每个粒子窗口至少含两个储存时刻。")
    settings = {"solution": solution, "dataset": dataset, "physics_id": physics_id}
    if not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", tag) for tag in settings.values()):
        raise ValueError("须提供实际 COMSOL 解标记、数据集标记与物理接口标识。")
    if stored_blocks:
        settings["block_frames"] = str(window)
    return _batch(
        bin_dir,
        bytecode,
        work,
        settings={"operation": "particle-read", "window": window, **settings},
        result="particles.csv",
        input_model=input_model,
        input_identity=input_identity,
        fingerprint_model=fingerprint_model,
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


def _info(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1:
        raise ValueError(f"原生结果摘要须恰有一行：{path}")
    return rows[0]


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


def read_particles(path: Path | str) -> Iterator[ParticleState]:
    """逐行读取唯一原生样本，校验跨窗重行及原始时序，不推断碰撞实体。"""
    path = Path(path)
    info = _info(path.with_name("particles-info.csv"))
    count = int(info["time_rows"])
    slots = int(info["particle_slots"])
    samples = int(info["window_samples"])
    if count <= 0 or slots <= 0 or samples < 2:
        raise ValueError("粒子结果摘要无效。")
    previous_row: list[list[str]] = []
    previous_time = -math.inf
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader, None) != [
            "window", "solution_index", "time_s", "slot", "particle_id",
            "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s",
        ]:
            raise ValueError("粒子结果列或量纲错误。")
        for window, first in enumerate(range(1, count + 1, samples)):
            for index in range(max(1, first - 1), min(count + 1, first + samples)):
                frame = []
                ids: set[int] = set()
                for slot in range(slots):
                    row = next(reader, [])
                    if len(row) != 11 or (int(row[0]), int(row[1]), int(row[3])) != (window, index, slot):
                        raise ValueError("粒子窗口覆盖、原生行号或槽位错误。")
                    frame.append(row[1:])
                    if index < first:
                        if frame[-1] != previous_row[slot]:
                            raise ValueError("跨窗重复的原生粒子样本不一致。")
                        continue
                    time = float(row[2])
                    if not math.isfinite(time) or time <= previous_time or row[2] != frame[0][1]:
                        raise ValueError("粒子储存时刻须严格递增，同一快照必须同刻。")
                    native_id = float(row[4])
                    identity = None
                    if not math.isnan(native_id):
                        if not native_id.is_integer() or native_id < 0 or int(native_id) in ids:
                            raise ValueError("粒子 ID 无效或同一时刻重复。")
                        identity = int(native_id)
                        ids.add(identity)
                    x, y, z, vx, vy, vz = map(float, row[5:])
                    yield ParticleState(index, time, slot, identity, (x, y, z), (vx, vy, vz))
                previous_row = frame
                previous_time = float(frame[0][1])
        if next(reader, None) is not None:
            raise ValueError("粒子结果超出声明的样本范围。")
