"""Combine one selected motion calculation with passive observations of the saved motion."""
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from ..invocations.operation import Submission
from ..physics.quantities import boolean, real64
from ..store.codecs.observations import (ObservationCoverageMismatch, observation_members,
                                         publish_observations, read_observations)
from ..store.results import Reference, extraction_source, open_result, record_result, verify_extraction
from ..tracing.crossings import observe_tracks
from ..tracing.observations import Observation, Recording, recording_planes


@dataclass(frozen=True)
class Flight:
    work: Path
    observation: Observation
    tracks: object | None
    extract_s: float = field(compare=False)


def _selection(planes, max_bracket_s):
    if max_bracket_s is not None:
        max_bracket_s = real64(max_bracket_s)
        if max_bracket_s <= 0:
            raise ValueError("Positive interpolation bracket required")
    return recording_planes(planes), max_bracket_s


def trace(source, *, scope: Submission, method, reader, planes, with_tracks=False,
          max_bracket_s=None, **conditions) -> Flight:
    """Select motion outside. Check explicitly limited recording before submitting."""
    with_tracks = boolean(with_tracks)
    selection = _selection(planes, max_bracket_s)
    recording = conditions.get("recording")
    if recording is not None and (type(recording) is not Recording or with_tracks
                                  or not recording.covers(Recording(selection[0]))):
        raise ValueError("Requested tracks or planes exceed the declared recording")
    work = method(scope, source, **conditions)
    start = perf_counter()
    tracks = reader.read_trajectories(work, source, trial=work.name) if with_tracks else None
    obs = _observe(work, source, reader, tracks, *selection)
    return Flight(work, obs, tracks, perf_counter() - start)


def extract(work, source, planes, *, reader, tracks=None, max_bracket_s=None):
    """Extract passive observations offline without a submission capability."""
    return _observe(work, source, reader, tracks, *_selection(planes, max_bracket_s))


def read_recorded(root, results, *, planes=(), replica=None):
    """Read registered ends or disjoint events, without a workbench, solver or new extraction."""
    planes = recording_planes(planes)
    parts, motion = [], None
    for ref in (results,) if isinstance(results, Reference) else results:
        names = {"particles.parquet"}
        if ref.output == "observations":
            names.add("events.parquet")
        elif ref.output != "ends" or planes:
            raise ObservationCoverageMismatch("Require the recorded planes or independent ends")
        with open_result(root, ref, replica=replica) as record:
            folder = record.files[0].path.parent
            if (len(record.sources) != 1 or record.kind != "record"
                    or {f.path for f in record.files} != {folder / n for n in names}):
                raise ValueError("Require one registered observation production")
            parent, = record.sources
            if motion is not None and parent != motion:
                raise ValueError("Different motion sources")
            motion = parent
            version, _, obs = read_observations(folder, attempt=motion.producer, method=record.method,
                                                ends_only=not planes, members=planes or None, with_version=True)
            if version != ref.producer:
                raise ValueError("Observation version mismatch")
            parts.append(obs)
    if not parts:
        raise ValueError("Select at least one result")
    return Observation.assemble(planes, parts)


def read_motion(root, result, source, *, reader, planes=(), max_bracket_s=None, replica=None):
    """Derive observations in memory from one selected native recording, with no publication."""
    planes, limit = _selection(planes, max_bracket_s)
    with open_result(root, result, replica=replica, required=reader.MOTION_FILES) as record:
        work = record.files[0].path.parent
        if (record.kind not in ("fly", "read", "solve") or work.name != result.producer
                or any(f.path.parent != work for f in record.files)):
            raise ValueError("Require one registered motion directory")
        return _from_motion(work, source, reader, None, planes, _method(reader, limit), limit)


def _method(reader, max_bracket_s):
    method = reader.EXTRACTION_METHOD
    if max_bracket_s is not None:
        method += f"/bracket_s={max_bracket_s!r}"
    return method


def preview_extraction(work, planes, *, reader, max_bracket_s=None):
    """Candidate event sets and gaps, without staging, execution or reading motion."""
    planes, limit = _selection(planes, max_bracket_s)
    available = tuple(observation_members(work, planes, _method(reader, limit)))
    covered = {p for _, members in available for p in members}
    return available, tuple(p for p in planes if p not in covered)


def _observe(work, source, reader, tracks, planes, max_bracket_s):
    method = _method(reader, max_bracket_s)
    if tracks is not None:
        reader.require_tracks(work, source, tracks, trial=work.name)
    parts, missing = [], planes
    for folder, recorded in observation_members(work, planes, method):
        wanted = tuple(p for p in missing if p in recorded)
        if planes and not wanted:
            continue
        try:
            version, _, obs = read_observations(folder, attempt=work.name, source=source, planes=recorded,
                                                 method=method, with_version=True,
                                                 members=wanted if wanted != recorded else None)
        except ObservationCoverageMismatch:
            continue
        verify_extraction(work, version, folder, "observations")
        parts.append(obs)
        missing = tuple(p for p in missing if p not in wanted)
        if not missing:
            return Observation.assemble(planes, parts)
    root, parent = extraction_source(work, "motion")
    obs = _from_motion(work, source, reader, tracks, missing, method, max_bracket_s)
    result = Observation.assemble(planes, [*parts, obs])
    version, tables = publish_observations(work, source, obs, replace=parent is None)
    if parent:
        record_result(root, version, (("observations", None, tables), ("ends", None, tables[:1])),
                      sources=(parent,), basis=method)
    return result


def _from_motion(work, source, reader, tracks, planes, method, limit):
    if tracks is None and hasattr(reader, "read_flight"):
        obs = reader.read_flight(work, source, planes, trial=work.name, method=method, max_bracket_s=limit)
    else:
        if tracks is None:
            tracks = reader.read_trajectories(work, source, trial=work.name)
            reader.require_tracks(work, source, tracks, trial=work.name)
        obs = observe_tracks(source, tracks.tracks, planes, method=method, max_bracket_s=limit)
    if obs.method != method or not obs.covers(planes):
        raise ValueError("New observations differ in method, plane or coverage")
    return obs
