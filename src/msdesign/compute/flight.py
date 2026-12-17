"""只在缺少相符分析时，从留存轨迹提取观测。"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from ..physics.quantities import boolean
from ..store.observations import ObservationCoverageMismatch, read_observations, write_observations
from ..tracing.observations import Observation, recording_planes


@dataclass(frozen=True)
class Flight:
    work: Path
    observation: Observation
    tracks: object | None


def prepare_basis(gem, voltages, *, solver, run, convergence, namespace, space=None, **options):
    op, name = solver.basis_request(run.inputs, gem, voltages, convergence, namespace=namespace, **options)
    if op.kind != "prepare":
        raise ValueError("场准备请求与动作不符")
    work = run.native(op, space=space)
    return work / name


def trace(source, *, run, tracer, planes, namespace, fresh=False, upstream=None,
          with_tracks=False, space=None, **options) -> Flight:
    """Only passive observation planes belong here. They cannot change native motion."""
    fresh, with_tracks = boolean(fresh), boolean(with_tracks)
    planes = recording_planes(planes)
    op = tracer.flight_request(run.inputs, source, namespace=namespace, **options)
    if op.kind != "fly":
        raise ValueError("粒子追踪请求与动作不符")
    work = run.native(op, fresh=fresh, upstream=upstream, space=space)
    tracks = tracer.read_trajectories(work, source) if with_tracks else None
    obs = extract(work, source, planes, tracer=tracer, tracks=tracks)
    return Flight(work, obs, tracks)


def extract(work, source, planes, *, tracer, tracks=None):
    """离线补提取。试次 ID 唯一定位不可改写的原始轨迹，面不影响 Fly。"""
    planes = recording_planes(planes)
    method = tracer.EXTRACTION_METHOD
    spec = json.dumps([method, [asdict(p) for p in planes]], sort_keys=True, allow_nan=False)
    variant = sha256(spec.encode()).hexdigest()[:20]
    folder = work.parent / "observations"
    path = folder / f"{work.name}-{variant}"
    if path.exists():
        try:
            _, obs = read_observations(path, attempt=work.name, source=source,
                                       planes=planes, method=method)
        except ObservationCoverageMismatch:
            # 仅在试次、母群与方法相符而覆盖不足时补提取。
            pass
        else:
            if tracks is not None:
                tracer.require_tracks(work, source, tracks)
            return obs
    obs = tracer.read_flight(work, source, planes, tracks=tracks)
    if obs.method != method or not obs.covers(planes):
        raise ValueError("新提取的观测与请求方法、观测面或完整覆盖不符")
    folder.mkdir(exist_ok=True)
    tmp = folder / uuid4().hex
    write_observations(tmp, source, obs, attempt=work.name)
    if path.exists():
        path.rename(folder / (path.name + ".invalid-" + tmp.name))
    tmp.rename(path)
    return obs
