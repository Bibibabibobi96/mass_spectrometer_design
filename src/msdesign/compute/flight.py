"""只在缺少相符分析时，从留存轨迹提取观测。"""
from dataclasses import asdict
from hashlib import sha256
import json
from uuid import uuid4

from ..store.observations import ObservationCoverageMismatch, read_observations, write_observations


def prepare_basis(gem, voltages, *, solver, run, convergence, namespace, space=None, **options):
    key, prepare, name = solver.basis_request(run, gem, voltages, convergence, **options)
    work = run.native("prepare", f"{namespace}/{key}", prepare, space=space)
    return work / name


def trace(source, *, run, tracer, planes, namespace=None, fresh=False, upstream=None,
          request=None, with_tracks=False, on_reserve=None, space=None, **options):
    planes = tuple(planes)
    if request is None:
        request = tracer.flight_request(run, source, planes, namespace=namespace, **options)
    elif options:
        raise ValueError("已生成的请求不能另传追踪参数")
    key, prepare = request
    work = run.native("fly", key, prepare, fresh=fresh, upstream=upstream,
                      on_reserve=on_reserve, space=space)
    tracks = tracer.read_trajectories(work, source) if with_tracks else None
    obs = extract(work, source, planes, tracer=tracer, tracks=tracks)
    return (work, obs, tracks) if with_tracks else (work, obs)


def extract(work, source, planes, *, tracer, tracks=None):
    """离线补提取。试次 ID 唯一定位不可改写的原始轨迹，面不影响 Fly。"""
    planes = tuple(planes)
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
    folder.mkdir(exist_ok=True)
    tmp = folder / uuid4().hex
    write_observations(tmp, source, obs, attempt=work.name)
    if path.exists():
        path.rename(folder / (path.name + ".invalid-" + tmp.name))
    tmp.rename(path)
    return obs
