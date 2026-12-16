"""已解模型的粒子提取请求和分窗记录校验。"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .batch import Batch, _batch, _info


@dataclass(frozen=True)
class ParticleState:
    solution_index: int
    time_s: float
    slot: int
    particle_id: int | None
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]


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
