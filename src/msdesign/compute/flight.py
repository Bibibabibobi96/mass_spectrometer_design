"""Combine one selected motion calculation with passive observations of the saved motion."""
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from ..invocations.operation import Submission
from ..physics.quantities import boolean, real64
from ..store.codecs.observations import ObservationCoverageMismatch, find_observations, publish_observations
from ..store.results import extraction_source, record_result, verify_extraction
from ..tracing.crossings import observe_tracks
from ..tracing.observations import Observation, recording_planes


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
    """Select the actual motion method outside. Observation changes never enter its request."""
    with_tracks = boolean(with_tracks)
    selection = _selection(planes, max_bracket_s)
    work = method(scope, source, **conditions)
    start = perf_counter()
    tracks = reader.read_trajectories(work, source, trial=work.name) if with_tracks else None
    obs = _observe(work, source, reader, tracks, *selection)
    return Flight(work, obs, tracks, perf_counter() - start)


def extract(work, source, planes, *, reader, tracks=None, max_bracket_s=None):
    """Extract passive observations offline without a submission capability."""
    return _observe(work, source, reader, tracks, *_selection(planes, max_bracket_s))


def _observe(work, source, reader, tracks, planes, max_bracket_s):
    method = reader.EXTRACTION_METHOD
    if max_bracket_s is not None:
        method += f"/bracket_s={max_bracket_s!r}"
    try:
        existing = find_observations(work, source, planes, method)
    except ObservationCoverageMismatch:
        existing = None
    if existing is None and tracks is None:
        tracks = reader.read_trajectories(work, source, trial=work.name)
    if tracks is not None:
        reader.require_tracks(work, source, tracks, trial=work.name)
    if existing is not None:
        version, folder, obs = existing
        verify_extraction(work, version, folder, "observations")
        return obs
    obs = observe_tracks(source, tracks.tracks, planes, method=method, max_bracket_s=max_bracket_s)
    if obs.method != method or not obs.covers(planes):
        raise ValueError("New observations differ in method, plane or coverage")
    root, parent = extraction_source(work, "motion")
    version, tables = publish_observations(work, source, obs, replace=parent is None)
    if parent:
        record_result(root, version, (("observations", None, tables),),
                      sources=(parent,), basis=method)
    return obs
