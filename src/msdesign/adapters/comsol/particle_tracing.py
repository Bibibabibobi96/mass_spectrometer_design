"""已解模型的粒子提取请求和分窗记录校验。"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Iterator

from ...particles.release import id64, ids
from ...physics.quantities import boolean, integer, real64
from ...tracing.terminal import State, StopReason, TrackEnd
from .batch import Batch, _batch, _run_model


@dataclass(frozen=True)
class ParticleState:
    solution_index: int
    time_s: float
    slot: int
    particle_id: int | None
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]


def _particle_settings(solution, dataset, physics_id, window, stored_blocks):
    if type(window) is not int or window < 2:
        raise ValueError("每个粒子窗口至少含两个储存时刻。")
    tags = {"solution": solution, "dataset": dataset, "physics_id": physics_id}
    if not all(isinstance(t, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", t) for t in tags.values()):
        raise ValueError("须提供实际 COMSOL 解标记、数据集标记与物理接口标识。")
    if boolean(stored_blocks):
        tags["block_frames"] = str(window)
    return {"operation": "particle-read", "window": window, **tags}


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
    inputs=None,
) -> Batch:
    """读取固定释放顺序的三维粒子。stored_blocks 仅适用于已核对的 6.4 单粒子场分块布局，window 必须等于原生块长。"""
    settings = _particle_settings(solution, dataset, physics_id, window, stored_blocks)
    return _batch(
        bin_dir,
        bytecode,
        work,
        settings=settings,
        input_model=input_model,
        input_identity=input_identity,
        inputs=inputs,
    )


def extract_particles(scope, bin_dir, version, input_model, *, solution, dataset, physics_id,
                      window, stored_blocks, output_bytes, space_bytes=None):
    settings = _particle_settings(solution, dataset, physics_id, window, stored_blocks)
    output_bytes = integer(output_bytes)
    if input_model is None or output_bytes < 0:
        raise ValueError("粒子提取需要已解模型与非负输出空间估计")

    def readback(work):
        info = json.loads((work/"particles-info.json").read_bytes())
        _layout(info)
        if int(info["window_samples"]) != window or info.get("id_basis") != (
                "release_slot" if stored_blocks else "pidx"):
            raise ValueError("原生样本的窗口或编号依据与请求不符")
        return "particles.jsonl"

    work, name = _run_model(scope, bin_dir, version, operation=settings["operation"],
                            parameters=settings, build=partial(_batch, settings=settings),
                            readback=readback, source_name="ParticleRun",
                            input_model=input_model, space_bytes=space_bytes, output_bytes=output_bytes)
    return work / name


def _layout(info):
    count = integer(info["time_rows"])
    slots = integer(info["particle_slots"])
    samples = integer(info["window_samples"])
    if count <= 0 or slots <= 0 or samples < 2 or info.get("id_basis") not in ("pidx", "release_slot"):
        raise ValueError("粒子结果摘要无效。")
    return count, slots, samples


def read_particles(path: Path | str) -> Iterator[ParticleState]:
    """逐行读取唯一原生样本，校验跨窗重行及原始时序，不推断碰撞实体。"""
    path = Path(path)
    count, slots, samples = _layout(json.loads(path.with_name("particles-info.json").read_bytes()))
    previous_row = []
    previous_time = -math.inf
    with path.open(newline="", encoding="utf-8") as file:
        reader = map(json.loads, file)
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
                    if (not isinstance(row, list) or len(row) != 11
                            or any(type(row[k]) is not int for k in (0, 1, 3))
                            or (row[0], row[1], row[3]) != (window, index, slot)):
                        raise ValueError("粒子窗口覆盖、原生行号或槽位错误。")
                    frame.append(row[1:])
                    if index < first:
                        if frame[-1] != previous_row[slot]:
                            raise ValueError("跨窗重复的原生粒子样本不一致。")
                        continue
                    time = real64(row[2])
                    if time <= previous_time or row[2] != frame[0][1]:
                        raise ValueError("粒子储存时刻须严格递增，同一快照必须同刻。")
                    identity = None
                    if row[4] is not None:
                        identity = id64(row[4])
                        if identity < 0 or identity in ids:
                            raise ValueError("粒子 ID 无效或同一时刻重复。")
                        ids.add(identity)
                    x, y, z, vx, vy, vz = (math.nan if v is None else real64(v) for v in row[5:])
                    yield ParticleState(index, time, slot, identity, (x, y, z), (vx, vy, vz))
                previous_row = frame
                previous_time = float(frame[0][1])
        if any(True for _ in reader):
            raise ValueError("粒子结果超出声明的样本范围。")


def read_particle_ends(path, source, *, native_ids, epoch_s):
    """Stream snapshots. Native IDs follow birth order and require independent mapping evidence."""
    epoch_s = real64(epoch_s)
    native_ids = ids(native_ids)
    by_id = {int(pid): i for i, pid in enumerate(native_ids)}
    count = len(source.particle_id)
    if len(native_ids) != count or len(by_id) != count or any(pid < 0 for pid in by_id):
        raise ValueError("需给出与出生行一一对应的原生编号")
    last = [None]*count
    complete = [True]*count
    time = -math.inf
    for sample in read_particles(path):
        if sample.slot == 0:
            previous, time = time, real64(epoch_s+sample.time_s)
            if time <= previous:
                raise ValueError("实验时钟无法区分相邻存储时刻")
        if sample.particle_id is None:
            continue
        if sample.particle_id not in by_id:
            raise ValueError("出现未绑定的原生粒子编号")
        i = by_id[sample.particle_id]
        if not all(map(math.isfinite, (*sample.position_m, *sample.velocity_m_s))):
            continue
        if time < source.time_s[i]:
            raise ValueError("原生状态早于出生")
        if (previous >= source.time_s[i]
                and (last[i] is None or last[i].solution_index != sample.solution_index-1)):
            complete[i] = False
        last[i] = sample
    ends = []
    for pid, ok, row in zip(source.particle_id, complete, last, strict=True):
        state = None if row is None else State(epoch_s+row.time_s, row.position_m, row.velocity_m_s)
        ends.append(TrackEnd(pid, StopReason.UNKNOWN, last=state,
                             complete=ok and state is not None and state.time_s == time))
    return tuple(ends)
