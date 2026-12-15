"""从原生回调生成可离线打开的观测。重启后缺少分析只补分析。"""
from uuid import uuid4
from ..store import read_observations, write_observations


def trace(source, *, run, key, prepare, tracer, planes, fresh=False):
    work = run.native("fly",key,prepare,fresh=fresh)
    path = run.root / "observations" / work.name
    if path.exists():
        return work, read_observations(path)[1]
    obs = tracer.read_flight(work,source,planes)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(uuid4().hex)
    write_observations(tmp,source,obs)
    tmp.rename(path)
    return work, obs
