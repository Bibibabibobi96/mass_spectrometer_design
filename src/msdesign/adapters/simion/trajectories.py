"""核对 SIMION 原生回调并从留存轨迹提取有向穿面。"""

import csv
from array import array
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...particles.release import ParticleRelease, numeric
from ...tracing.crossings import observe_tracks
from ...tracing.motion import SampledTrack, checked_tracks
from .inputs import birth_binding
from .terminal import TerminalEvidence, terminal


@dataclass(frozen=True)
class FlightTracks:
    """One native run and ordered release. Only the SI tracks enter common calculations."""

    work: Path
    source: ParticleRelease = field(repr=False)
    tracks: tuple[SampledTrack, ...]
    rf_voltage_v: tuple[np.ndarray, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "work", Path(self.work).absolute())
        object.__setattr__(self, "tracks", checked_tracks(self.source, self.tracks))
        for i, track in enumerate(self.tracks):
            if track.time_s[0] != self.source.time_s[i]:
                raise ValueError("原生轨迹须从出生时刻开始")
            if (not np.allclose(track.position_m[0], self.source.position_m[i], atol=1e-12, rtol=0.)
                    or not np.allclose(track.velocity_m_s[0], self.source.velocity_m_s[i], atol=1e-8, rtol=0.)):
                raise ValueError("原生出生位置或速度与母群不同")
        if self.rf_voltage_v is not None:
            series = tuple(numeric(volts, track.time_s.shape)
                           for volts, track in zip(self.rf_voltage_v, self.tracks, strict=True))
            object.__setattr__(self, "rf_voltage_v", series)


def read_trajectories(work, source):
    """验证完整原生证据和真实初始相空间，按母粒子顺序返回 SI 轨迹。"""
    work = Path(work).absolute()
    if (work / "fly_started").read_bytes() != b"started\n" or (
            work / "fly_completed").read_bytes() != b"completed\n":
        raise ValueError("SIMION Fly 标记不完整")
    with (work / "config.lua").open(encoding="ascii") as config:
        if config.readline().rstrip() != birth_binding(source):
            raise ValueError("SIMION 槽位与出生母群的对应依据缺失或不符")
        header = config.readline()
    evidence = (TerminalEvidence(work/"terminal.json", header, source)
                if header.startswith("-- msdesign terminal ") else None)
    if evidence is None and (work/"terminal.json").exists():
        raise ValueError("SIMION 终态缺少工作台配置")
    tracks = [array("d") for _ in source.particle_id]
    endpoints = [None] * len(tracks)
    terminal_us = [None] * len(tracks)
    incidents = [set() for _ in tracks]
    last_step = [None] * len(tracks)
    voltages = [array("d") for _ in tracks]
    with (work / "trajectory.csv").open(newline="", encoding="ascii") as handle:
        reader = csv.reader(handle)
        expected_columns = ("kind", "ion", "tof_us", "x_mm", "y_mm", "z_mm",
                            "vx_mm_us", "vy_mm_us", "vz_mm_us", "instance", "splat")
        header = next(reader, ())
        if tuple(header) not in (expected_columns, (*expected_columns, "rf_voltage_v")):
            raise ValueError("SIMION trajectory CSV header differs")
        has_rf = header[11:12] == ["rf_voltage_v"] and not (evidence and "drive_groups" in evidence.config)
        for record in reader:
            if len(record) != len(header):
                raise ValueError("SIMION 轨迹记录列数不符")
            kind, number = record[:2]
            i = int(number) - 1
            if not 0 <= i < len(tracks):
                raise ValueError("SIMION ion ordinal differs from the release cohort")
            track = tracks[i]
            state = list(map(float, record[2:9]))
            instance, splat = map(int, record[9:11])
            if endpoints[i] is not None or (not track and kind != "birth"):
                raise ValueError("SIMION particle callback order differs")
            if len(track)//7-1 in incidents[i] and (kind != "step" or splat or list(track[-7:-3]) != state[:4]):
                raise ValueError("碰撞前后须为同一步同位置的入射与出射")
            if kind == "incident":
                if not evidence or "hs1" not in evidence.config or splat or state[0] <= track[-7]:
                    raise ValueError("缺少 HS1 依据或碰撞时刻无效")
                incidents[i].add(len(track)//7)
                track.extend(state)
            elif kind in ("duration", "terminal"):
                terminal_us[i] = state[0]
                # Terminate can reconstruct the accepted clock one float away.
                # Preserve the raw terminal clock for independent evidence checks.
                if (evidence and evidence.config.get("guard") and (kind == "duration" or splat != 0)
                        and list(track[-6:]) == state[1:] and np.nextafter(state[0], track[-7]) == track[-7]):
                    state[0] = track[-7]
                if evidence and (last_step[i] is None or last_step[i][:2] != (instance, splat) or
                        (kind == "duration" and evidence.config.get("guard") and list(track[-7:]) != state)):
                    raise ValueError("终止缺少相符的原生步点")
                # The duration stop is requested from Other_Actions after
                # recording the attempted step. Terminate can return the
                # exact preceding accepted state, even with no native splat.
                rollback = (kind == "duration" and len(track) >= 14 and state[0] < track[-7]
                            and list(track[-14:-7]) == state)
                if rollback:
                    del track[-7:]
                    if has_rf:
                        voltages[i].pop()
                track.extend(state)
                attempted_us = last_step[i][2] if last_step[i] else state[0]
                endpoints[i] = kind, instance, splat, rollback, attempted_us
            elif (kind == "birth" and not track) or kind == "step":
                if kind == "step":
                    last_step[i] = instance, splat, state[0]
                # Native Other_Actions can report the failed contact attempt
                # at a later time than the last accepted state in Terminate.
                if kind == "birth" or splat == 0:
                    track.extend(state)
            else:
                raise ValueError("SIMION particle callback kind differs")
            if has_rf and len(voltages[i]) < len(track)//7:
                voltages[i].append(float(record[11]))

    result, rf = [], []
    for i, raw in enumerate(tracks):
        if len(raw) < 14 or endpoints[i] is None:
            raise ValueError("SIMION source or termination callback missing")
        native = np.frombuffer(raw, dtype=np.float64).reshape(-1, 7)
        elapsed = native[:, 0]*1e-6
        position = native[:, 1:4]*1e-3
        velocity = native[:, 4:7]*1e3
        if not np.all(np.isfinite(native)) or elapsed[0] != 0 or np.any(np.diff(elapsed) < 0):
            raise ValueError("原生轨迹须有限且按粒子飞行时刻单调")
        same_time = np.flatnonzero(np.diff(elapsed) == 0)
        regular = np.setdiff1d(same_time, list(incidents[i])) if incidents[i] else same_time
        if np.any(native[regular + 1] != native[regular]):
            raise ValueError("原生同一时刻有冲突位置或速度")
        keep = np.r_[True, np.diff(elapsed) > 0]
        for j in incidents[i]:
            if np.array_equal(native[j], native[j+1]):
                raise ValueError("碰撞事件缺失实际速度变化")
            keep[j+1] = True
        time = source.time_s[i]+elapsed[keep]
        if np.any((np.diff(time) <= 0) & (np.diff(elapsed[keep]) > 0)):
            raise ValueError("实验时钟无法分辨相邻原生步点")
        points = position[keep]
        end = terminal(evidence, i, source.particle_id[i], endpoints[i], time, points, terminal_us[i], velocity[-1])
        result.append(SampledTrack(time, points, velocity[keep], end))
        if has_rf:
            voltage = np.asarray(voltages[i])
            if np.any(voltage[same_time + 1] != voltage[same_time]):
                raise ValueError("原生同一时刻有冲突的 RF 电压")
            rf.append(voltage[keep])
    return FlightTracks(work, source, tuple(result), tuple(rf) if has_rf else None)


EXTRACTION_METHOD = "simion_accepted_step_linear_v8"


def require_tracks(work, source, tracks):
    if tracks.work != Path(work).absolute():
        raise ValueError("轨迹与所选试次不符")
    source.require_same_births(tracks.source)


def read_flight(work, source, planes, *, tracks=None):
    if tracks is None:
        tracks = read_trajectories(work, source)
    else:
        require_tracks(work, source, tracks)
    return observe_tracks(source, tracks.tracks, planes, method=EXTRACTION_METHOD)
