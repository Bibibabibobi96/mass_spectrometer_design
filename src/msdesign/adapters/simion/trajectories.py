"""Check SIMION callbacks and extract directed crossings from saved trajectories."""

import json
from array import array
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...fields.samples import Readings
from ...geometry.shapes import ObservationPlane
from ...particles.release import ParticleRelease
from ...physics.quantities import vector
from ...tracing.crossings import observe_tracks
from ...tracing.motion import MotionOrigin, SampledTrack, checked_tracks
from .inputs import MOTION_FILES, birth_binding, selected_window
from .terminal import TerminalEvidence, terminal
from .voltages import _accepted_fields_v_m


@dataclass(frozen=True)
class FlightTracks:
    """One native run and ordered release. Only the SI tracks enter common calculations."""

    work: Path
    source: ParticleRelease = field(repr=False)
    tracks: tuple[SampledTrack, ...]
    accepted_fields_v_m: tuple[np.ndarray, ...] | None = field(default=None, repr=False, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "work", Path(self.work).absolute())
        object.__setattr__(self, "tracks", checked_tracks(self.source, self.tracks))
        for i, track in enumerate(self.tracks):
            if track.time_s[0] != self.source.time_s[i]:
                raise ValueError("Native trajectory must start at birth")
            if (not np.allclose(track.position_m[0], self.source.position_m[i], atol=1e-12, rtol=0.)
                    or not np.allclose(track.velocity_m_s[0], self.source.velocity_m_s[i], atol=1e-8, rtol=0.)):
                raise ValueError("Native birth position or velocity differs from population")

    def readings(self, particle_id, *, condition):
        """Only native field evaluations matched to accepted states of this birth."""
        if self.accepted_fields_v_m is None:
            raise ValueError("Accepted fields were not read")
        i, = self.source.rows_for([particle_id], coverage="subset")
        track = self.tracks[i]
        return Readings("electric_v_m", condition, track.position_m, track.time_s,
                        self.accepted_fields_v_m[i], source="integration",
                        sample_key=track.origin.sample_key(track.particle_id))


def _evidence(work, source):
    if (work / "fly_started").read_bytes() != b"started\n" or (
            work / "fly_completed").read_bytes() != b"completed\n":
        raise ValueError("Incomplete SIMION Fly marker")
    with (work / "config.lua").open(encoding="ascii") as config:
        if config.readline().rstrip() != birth_binding(source):
            raise ValueError("Missing or invalid SIMION slot-to-birth mapping")
        header = config.readline()
    evidence = (TerminalEvidence(work/"terminal.json", header, source)
                if header.startswith("-- msdesign terminal ") else None)
    if evidence is None and (work/"terminal.json").exists():
        raise ValueError("Terminal data lacks workbench settings")
    return evidence


def occupied_nodes(work, source, *, slot, axis, index):
    """Return the role and world SI positions of occupied nodes on one PA layer."""
    evidence = _evidence(Path(work), source)
    if evidence is None:
        raise ValueError("Missing native array evidence")
    return evidence.occupied_nodes(slot, axis, index)


def contact_inputs(work, source):
    """Preserve all active contact grids for reattribution, not the separate force grids."""
    work = Path(work).absolute()
    evidence = _evidence(work, source)
    if evidence is None:
        raise ValueError("Missing contact evidence")
    grids = evidence.grids[evidence.field_slots:] if "collision" in evidence.config else evidence.grids
    return tuple(work/name for name in MOTION_FILES) + tuple(g.label_path() for g in grids)


def _track_clock_s(stamps_us, birth_s, edges_s):
    """Preserve both states of a collision on the same side of each drive edge."""
    time = birth_s+stamps_us*1e-6
    if len(edges_s):
        edges = np.r_[-np.inf, edges_s, np.inf]
        offsets = edges*1e6-birth_s*1e6
        right = np.searchsorted(offsets, stamps_us, side="right")
        lo, hi = edges[right-1], edges[right]
        time = np.where(stamps_us == offsets[right-1], lo, np.clip(time, lo, np.nextafter(hi, -np.inf)))
    if np.any((np.diff(time) <= 0) & (np.diff(stamps_us) > 0)):
        raise ValueError("Clock cannot resolve adjacent native steps")
    return time


def read_trajectories(work, source, *, trial=None, with_fields=False):
    """Check native evidence and initial phase space, returning SI tracks in parent order."""
    work = Path(work).absolute()
    evidence = _evidence(work, source)
    if evidence and "recording" in evidence.config:
        raise ValueError("Partial recording cannot supply complete trajectories")
    return _read(work, source, evidence, trial, with_fields)


def _read(work, source, evidence, trial, with_fields=False):
    tracks = [array("d") for _ in source.particle_id]
    endpoints = [None] * len(tracks)
    terminal_us = [None] * len(tracks)
    incidents = [set() for _ in tracks]
    last_step = [None] * len(tracks)
    with (work / "trajectory.jsonl").open(newline="", encoding="ascii") as handle:
        reader = map(json.JSONDecoder().decode, handle)
        expected_columns = ("kind", "ion", "tof_us", "x_mm", "y_mm", "z_mm",
                            "vx_mm_us", "vy_mm_us", "vz_mm_us", "instance", "splat")
        header = next(reader, ())
        if header != list(expected_columns):
            raise ValueError("SIMION trajectory columns or units mismatch")
        for record in reader:
            if (not isinstance(record, list) or len(record) != len(header)
                    or type(record[1]) is not int or type(record[9]) is not int or type(record[10]) is not int
                    or not set(map(type, record[2:9])) <= {int, float}):
                raise ValueError("Wrong SIMION trajectory column count")
            kind, number = record[:2]
            i = number - 1
            if not 0 <= i < len(tracks):
                raise ValueError("SIMION ion ordinal differs from the release cohort")
            track = tracks[i]
            state = list(map(float, record[2:9]))
            instance, splat = record[9:11]
            if evidence and "collision" in evidence.config and kind in ("birth", "step") and splat == 0:
                rows = evidence.config["collision"]
                selected = selected_window(rows, state[1:4])
                k = instance-1-evidence.field_slots
                if (selected is None and instance != 0 or selected is not None
                        and not (0 <= k < len(rows) and rows[k] is selected)):
                    raise ValueError("Contact PA differs from selected region")
            if endpoints[i] is not None or (not track and kind != "birth"):
                raise ValueError("SIMION particle callback order differs")
            if len(track)//7-1 in incidents[i] and (kind != "step" or splat or list(track[-7:-3]) != state[:4]):
                raise ValueError("Incoming and outgoing states require same step and position")
            if kind == "incident":
                if not evidence or "hs1" not in evidence.config or splat or state[0] <= track[-7]:
                    raise ValueError("Missing HS1 evidence or invalid collision time")
                incidents[i].add(len(track)//7)
                track.extend(state)
            elif kind in ("duration", "controlled", "terminal"):
                terminal_us[i] = state[0]
                # Terminate can reconstruct the accepted clock one float away.
                # Preserve the raw terminal clock for independent evidence checks.
                if (evidence and evidence.config.get("guard") and (kind != "terminal" or splat != 0)
                        and list(track[-6:]) == state[1:] and np.nextafter(state[0], track[-7]) == track[-7]):
                    state[0] = track[-7]
                if evidence and (last_step[i] is None or last_step[i][:2] != (instance, splat) or
                        (kind != "terminal" and evidence.config.get("guard") and list(track[-7:]) != state)):
                    raise ValueError("Termination lacks matching native step")
                # The duration stop is requested from Other_Actions after
                # recording the attempted step. Terminate can return the
                # exact preceding accepted state, even with no native splat.
                rollback = (kind == "duration" and len(track) >= 14 and state[0] < track[-7]
                            and list(track[-14:-7]) == state)
                if rollback:
                    del track[-7:]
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

    result = []
    states = []
    origin = MotionOrigin(source, trial)
    for i, raw in enumerate(tracks):
        if len(raw) < 14 or endpoints[i] is None:
            raise ValueError("SIMION source or termination callback missing")
        native = np.frombuffer(raw, dtype=np.float64).reshape(-1, 7)
        elapsed = native[:, 0]*1e-6
        position = native[:, 1:4]*1e-3
        velocity = native[:, 4:7]*1e3
        if not np.all(np.isfinite(native)) or elapsed[0] != 0 or np.any(np.diff(elapsed) < 0):
            raise ValueError("Expected finite monotonic per-particle native tracks")
        same_time = np.flatnonzero(np.diff(elapsed) == 0)
        regular = np.setdiff1d(same_time, list(incidents[i])) if incidents[i] else same_time
        if np.any(native[regular + 1] != native[regular]):
            raise ValueError("Conflicting simultaneous native positions or velocities")
        keep = np.r_[True, np.diff(elapsed) > 0]
        for j in incidents[i]:
            if np.array_equal(native[j], native[j+1]):
                raise ValueError("Collision lacks velocity change")
            keep[j+1] = True
        edges = evidence.config.get("breaks_s", ()) if evidence else ()
        time = _track_clock_s(native[keep, 0], source.time_s[i], edges)
        points = position[keep]
        if with_fields:
            states.append(native[keep, :4])
        if evidence and "ballistic" in evidence.config:
            path = source.position_m[i]+elapsed[:, None]*source.velocity_m_s[i]
            if (not np.allclose(velocity, source.velocity_m_s[i], atol=1e-10, rtol=2e-12)
                    or not np.allclose(position, path, atol=1e-14, rtol=2e-12)):
                raise ValueError("Nonballistic trajectory invalidates contact control")
        end = terminal(evidence, i, source.particle_id[i], endpoints[i], time, points, terminal_us[i], velocity[-1])
        result.append(SampledTrack(time, points, velocity[keep], end, origin=origin))
    fields = None
    if with_fields:
        if not evidence or "drive_groups" not in evidence.config:
            raise ValueError("Need native dynamic drive records for accepted fields")
        fields = _accepted_fields_v_m(work, source, states, evidence.births_us)
    return FlightTracks(work, source, tuple(result), accepted_fields_v_m=fields)


EXTRACTION_METHOD = "simion_accepted_step_linear_v11"


def require_tracks(work, source, tracks, *, trial=None):
    if (type(tracks) is not FlightTracks or tracks.work != Path(work).absolute()
            or trial is not None and tracks.tracks and tracks.tracks[0].origin.trial != trial):
        raise ValueError("Trajectory differs from selected trial")
    source.require_same_births(tracks.source)


def read_flight(work, source, planes, *, tracks=None, trial=None, max_bracket_s=None, method=EXTRACTION_METHOD):
    planes = tuple(planes)
    if tracks is None:
        work = Path(work).absolute()
        evidence = _evidence(work, source)
        if evidence and "recording" in evidence.config:
            kept = tuple(ObservationPlane(**p) for p in evidence.config["recording"]["planes"])
            if not set(planes) <= set(kept):
                raise ValueError("Requested plane outside recorded coverage")
        tracks = _read(work, source, evidence, trial)
    else:
        require_tracks(work, source, tracks, trial=trial)
    return observe_tracks(source, tracks.tracks, planes, method=method, max_bracket_s=max_bracket_s)


def read_window(work, source, particle_id, *, window_s=None):
    """Return measured times, positions and velocities only inside proven coverage."""
    work = Path(work).absolute()
    i, = source.rows_for([particle_id], coverage="subset")
    evidence = _evidence(work, source)
    kept = evidence.config.get("recording") if evidence else None
    lo, hi = vector(window_s, 2) if window_s is not None else (-np.inf, np.inf)
    if lo > hi or (kept and particle_id not in kept["particle_ids"]
                   and not any(a <= lo <= hi <= b for a, b in kept["windows_s"])):
        raise ValueError("Requested diagnostic outside recorded coverage")
    track = _read(work, source, evidence, work.name).tracks[i]
    rows = slice(track.time_s.searchsorted(lo), track.time_s.searchsorted(hi, side="right"))
    return track.time_s[rows], track.position_m[rows], track.velocity_m_s[rows]
