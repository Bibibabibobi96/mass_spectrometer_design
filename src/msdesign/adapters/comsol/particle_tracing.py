"""Extract solved particles and validate windowed records."""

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
        raise ValueError("Each particle window needs two saved times")
    tags = {"solution": solution, "dataset": dataset, "physics_id": physics_id}
    if not all(isinstance(t, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", t) for t in tags.values()):
        raise ValueError("Specify actual COMSOL solution, dataset and physics tags")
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
    """Read fixed release order. For verified 6.4 single-particle stored_blocks, use native block length as window."""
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
        raise ValueError("Extraction requires solved model and nonnegative output size estimate")

    def readback(work):
        info = json.loads((work/"particles-info.json").read_bytes())
        _layout(info)
        if int(info["window_samples"]) != window or info.get("id_basis") != (
                "release_slot" if stored_blocks else "pidx"):
            raise ValueError("Sample window or numbering mismatch")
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
        raise ValueError("Invalid particle result summary")
    return count, slots, samples


def read_particles(path: Path | str) -> Iterator[ParticleState]:
    """Read unique native rows, check overlaps and times without inferring contact bodies."""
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
            raise ValueError("Invalid particle columns or dimensions")
        for window, first in enumerate(range(1, count + 1, samples)):
            for index in range(max(1, first - 1), min(count + 1, first + samples)):
                frame = []
                ids: set[int] = set()
                for slot in range(slots):
                    row = next(reader, [])
                    if (not isinstance(row, list) or len(row) != 11
                            or any(type(row[k]) is not int for k in (0, 1, 3))
                            or (row[0], row[1], row[3]) != (window, index, slot)):
                        raise ValueError("Invalid particle coverage, native row or slot")
                    frame.append(row[1:])
                    if index < first:
                        if frame[-1] != previous_row[slot]:
                            raise ValueError("Conflicting overlapping native samples")
                        continue
                    time = real64(row[2])
                    if time <= previous_time or row[2] != frame[0][1]:
                        raise ValueError("Times must increase strictly and match within each snapshot")
                    identity = None
                    if row[4] is not None:
                        identity = id64(row[4])
                        if identity < 0 or identity in ids:
                            raise ValueError("Invalid or duplicate simultaneous particle ID")
                        ids.add(identity)
                    x, y, z, vx, vy, vz = (math.nan if v is None else real64(v) for v in row[5:])
                    yield ParticleState(index, time, slot, identity, (x, y, z), (vx, vy, vz))
                previous_row = frame
                previous_time = float(frame[0][1])
        if any(True for _ in reader):
            raise ValueError("Particle result outside sample range")


def read_particle_ends(path, source, *, native_ids, epoch_s):
    """Stream snapshots. Native IDs follow birth order and require independent mapping evidence."""
    epoch_s = real64(epoch_s)
    native_ids = ids(native_ids)
    by_id = {int(pid): i for i, pid in enumerate(native_ids)}
    count = len(source.particle_id)
    if len(native_ids) != count or len(by_id) != count or any(pid < 0 for pid in by_id):
        raise ValueError("Native IDs must correspond to birth rows")
    last = [None]*count
    complete = [True]*count
    time = -math.inf
    for sample in read_particles(path):
        if sample.slot == 0:
            previous, time = time, real64(epoch_s+sample.time_s)
            if time <= previous:
                raise ValueError("Clock cannot resolve adjacent samples")
        if sample.particle_id is None:
            continue
        if sample.particle_id not in by_id:
            raise ValueError("Unbound native particle ID")
        i = by_id[sample.particle_id]
        if not all(map(math.isfinite, (*sample.position_m, *sample.velocity_m_s))):
            continue
        if time < source.time_s[i]:
            raise ValueError("Native state before birth")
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
