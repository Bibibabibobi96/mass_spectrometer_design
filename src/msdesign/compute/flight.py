"""Extract from saved tracks only when matching analysis is absent."""
from dataclasses import dataclass
from pathlib import Path

from ..physics.quantities import boolean
from ..store.codecs.observations import ObservationCoverageMismatch, find_observations, publish_observations
from ..tracing.observations import Observation, recording_planes


@dataclass(frozen=True)
class Flight:
    work: Path
    observation: Observation
    tracks: object | None


def prepare_basis(gem, voltages, *, solver, run, convergence, namespace, space=None, **options):
    op, name = solver.basis_request(run.inputs, gem, voltages, convergence, namespace=namespace, **options)
    if op.kind != "prepare":
        raise ValueError("Field request action mismatch")
    work = run.submit(op, space=space)
    return work / name


def trace(source, *, run, tracer, planes, namespace, fresh=False, upstream=None,
          with_tracks=False, space=None, **options) -> Flight:
    """Only passive observation planes belong here. They cannot change native motion."""
    fresh, with_tracks = boolean(fresh), boolean(with_tracks)
    planes = recording_planes(planes)
    op = tracer.flight_request(run.inputs, source, namespace=namespace, **options)
    if op.kind != "fly":
        raise ValueError("Tracking request action mismatch")
    work = run.submit(op, fresh=fresh, upstream=upstream, space=space)
    tracks = tracer.read_trajectories(work, source, trial=work.name) if with_tracks else None
    obs = extract(work, source, planes, tracer=tracer, tracks=tracks)
    return Flight(work, obs, tracks)


def extract(work, source, planes, *, tracer, tracks=None):
    """Offline extraction uses immutable tracks by trial ID. Planes do not affect Fly."""
    planes = recording_planes(planes)
    method = tracer.EXTRACTION_METHOD
    try:
        existing = find_observations(work, source, planes, method)
    except ObservationCoverageMismatch:
        existing = None
    if existing is not None:
        if tracks is not None:
            tracer.require_tracks(work, source, tracks, trial=work.name)
        return existing
    obs = tracer.read_flight(work, source, planes, tracks=tracks, trial=work.name)
    if obs.method != method or not obs.covers(planes):
        raise ValueError("New observations differ in method, plane or coverage")
    publish_observations(work, source, obs)
    return obs
