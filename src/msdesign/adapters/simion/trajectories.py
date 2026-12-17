"""核对 SIMION 原生回调并从留存轨迹提取有向穿面。"""

import csv
from array import array
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...particles.release import ParticleRelease, id64
from ...tracing.observations import Observation
from ...tracing.terminal import TerminalReason
from .requests import birth_binding


@dataclass(frozen=True)
class Trajectory:
    particle_id: int
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    terminal_reason: TerminalReason
    rf_voltage_v: np.ndarray | None = None
    source: ParticleRelease = field(kw_only=True, repr=False, compare=False)
    work: Path = field(kw_only=True, repr=False)


def read_trajectories(work, source):
    """验证完整原生证据和真实初始相空间，按母粒子顺序返回 SI 轨迹。"""
    work = Path(work).absolute()
    if (work / "fly_started").read_bytes() != b"started\n" or (
            work / "fly_completed").read_bytes() != b"completed\n":
        raise ValueError("SIMION Fly 标记不完整")
    with (work / "config.lua").open(encoding="ascii") as config:
        if config.readline().rstrip() != birth_binding(source):
            raise ValueError("SIMION 槽位与出生母群的对应依据缺失或不符")
    tracks = [array("d") for _ in source.particle_id]
    endpoints = [None] * len(tracks)
    voltages = [array("d") for _ in tracks]
    with (work / "trajectory.csv").open(newline="", encoding="ascii") as handle:
        reader = csv.reader(handle)
        expected_columns = ("kind", "ion", "tof_us", "x_mm", "y_mm", "z_mm",
                            "vx_mm_us", "vy_mm_us", "vz_mm_us", "instance", "splat")
        header = next(reader, ())
        if tuple(header[:len(expected_columns)]) != expected_columns:
            raise ValueError("SIMION trajectory CSV header differs")
        has_rf = header[11:12] == ["rf_voltage_v"]
        for record in reader:
            kind, number = record[:2]
            i = int(number) - 1
            if not 0 <= i < len(tracks):
                raise ValueError("SIMION ion ordinal differs from the release cohort")
            track = tracks[i]
            state = list(map(float, record[2:9]))
            instance, splat = map(int, record[9:11])
            if endpoints[i] is not None or (not track and kind != "birth"):
                raise ValueError("SIMION particle callback order differs")
            if kind in ("duration", "terminal"):
                # The duration stop is requested from Other_Actions after
                # recording the attempted step. Terminate can return the
                # exact preceding accepted state, even with no native splat.
                if (kind == "duration" and len(track) >= 14 and state[0] < track[-7]
                        and list(track[-14:-7]) == state):
                    del track[-7:]
                    if has_rf:
                        voltages[i].pop()
                track.extend(state)
                endpoints[i] = kind, instance, splat
            elif (kind == "birth" and not track) or kind == "step":
                # Native Other_Actions can report the failed contact attempt
                # at a later time than the last accepted state in Terminate.
                if kind == "birth" or splat == 0:
                    track.extend(state)
            else:
                raise ValueError("SIMION particle callback kind differs")
            if has_rf and len(voltages[i]) < len(track)//7:
                voltages[i].append(float(record[11]))

    result = []
    for i, raw in enumerate(tracks):
        if len(raw) < 14 or endpoints[i] is None:
            raise ValueError("SIMION source or termination callback missing")
        native = np.frombuffer(raw, dtype=np.float64).reshape(-1, 7)
        elapsed = native[:, 0]*1e-6
        position = native[:, 1:4]*1e-3
        velocity = native[:, 4:7]*1e3
        if not np.all(np.isfinite(native)) or elapsed[0] != 0 or np.any(np.diff(elapsed) < 0):
            raise ValueError("原生轨迹须有限且按粒子飞行时刻单调")
        if (not np.allclose(position[0], source.position_m[i], atol=1e-12, rtol=0.)
                or not np.allclose(velocity[0], source.velocity_m_s[i], atol=1e-8, rtol=0.)):
            raise ValueError("原生出生位置或速度与母群不同")
        same_time = np.flatnonzero(np.diff(elapsed) == 0)
        if np.any(native[same_time + 1] != native[same_time]):
            raise ValueError("原生同一时刻有冲突位置或速度")
        keep = np.r_[True, np.diff(elapsed) > 0]
        end, instance, splat = endpoints[i]
        if end == "duration":
            reason = TerminalReason.DURATION
        elif splat == -1 and instance > 0:
            reason = TerminalReason.COLLISION
        elif instance == 0:
            reason = TerminalReason.DOMAIN_EXIT
        else:
            reason = TerminalReason.UNKNOWN
        result.append(Trajectory(int(source.particle_id[i]), source.time_s[i]+elapsed[keep],
                                 position[keep], velocity[keep], reason,
                                 np.asarray(voltages[i])[keep] if has_rf else None, source=source, work=work))
    return tuple(result)


EXTRACTION_METHOD = "simion_accepted_step_linear_v2"


def require_tracks(work, source, tracks):
    """Cached terminal evidence must come from this same flight and ordered release."""
    work = Path(work).absolute()
    if len(tracks) != len(source.particle_id):
        raise ValueError("轨迹未覆盖完整母群")
    if not tracks:
        return
    bound = tracks[0].source
    source.require_same_births(bound)
    for track, pid in zip(tracks, source.particle_id, strict=True):
        if track.work != work:
            raise ValueError("轨迹与所选试次不符")
        if track.source is not bound or id64(track.particle_id) != pid:
            raise ValueError("轨迹 ID 与出生母群行序不符")


def read_flight(work, source, planes, *, tracks=None):
    """线性内插已留存的原生步点；剔除出生在面和同侧切触。"""
    ids, times, points, velocities, plane_indices, directions, crossings = ([] for _ in range(7))
    if tracks is None:
        tracks = read_trajectories(work, source)
    else:
        require_tracks(work, source, tracks)
    reasons = []
    for track in tracks:
        reasons.append(track.terminal_reason)
        for index, plane in enumerate(planes):
            axis = plane.axis_index
            offset = track.position_m[:, axis] - plane.z_m
            off_plane = np.flatnonzero(offset)
            counts = {-1: 0, 1: 0}
            before, after = off_plane[:-1], off_plane[1:]
            candidates = ((np.signbit(offset[before]) != np.signbit(offset[after]))
                          & (after-before <= 2))
            pairs = zip(before[candidates], after[candidates], strict=True)
            if (track.terminal_reason == TerminalReason.DURATION and len(offset) > 1
                    and offset[-1] == 0 and offset[-2] != 0):
                from itertools import chain
                pairs = chain(pairs, [(len(offset)-2, len(offset)-1)])
            for start, end in pairs:
                sign = -int(np.sign(offset[start]))
                if end-start == 2:
                    start += 1
                    fraction = 0.
                else:
                    fraction = -offset[start] / (offset[end]-offset[start])
                point, velocity, time = [
                    values[start]+fraction*(values[end]-values[start])
                    for values in (track.position_m, track.velocity_m_s, track.time_s)]
                point[axis] = plane.z_m
                if not plane.contains(point) or sign * velocity[axis] <= 0:
                    continue
                counts[sign] += 1
                ids.append(track.particle_id)
                times.append(time)
                points.append(point)
                velocities.append(velocity)
                plane_indices.append(index)
                directions.append(sign)
                crossings.append(counts[sign])
    return Observation(tuple(planes), (-1, 1), True, np.array(ids, dtype=np.int64), np.asarray(times),
                       np.array(points).reshape((-1, 3)), np.array(velocities).reshape((-1, 3)),
                       np.array(plane_indices, dtype=np.int64), np.array(directions, dtype=np.int64),
                       np.array(crossings, dtype=np.int64),
                       tuple(reasons), method=EXTRACTION_METHOD, source=source)
