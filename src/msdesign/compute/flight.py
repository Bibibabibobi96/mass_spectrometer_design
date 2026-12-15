"""从原生回调生成可离线打开的观测。重启后缺少分析只补分析。"""
from uuid import uuid4
from ..store import read_observations, write_observations


def prepare_basis(gem, voltages, *, solver, run, convergence, namespace):
    """按几何、网格、电压、收敛条件和原生程序复用一份空间响应。"""
    key, prepare, result = solver.basis_request(run,gem,voltages,convergence)
    work = run.native("prepare", f"{namespace}/{key}", prepare, validate=result)
    return result(work)


def trace(source, *, run, tracer, planes, namespace, fresh=False, upstream=None, **options):
    key, prepare = tracer.flight_request(run,source,planes,namespace=namespace,**options)
    work = run.native("fly",key,prepare,fresh=fresh,upstream=upstream)
    path = run.root / "observations" / work.name
    if path.exists():
        return work, read_observations(path)[1]
    obs = tracer.read_flight(work,source,planes)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(uuid4().hex)
    write_observations(tmp,source,obs)
    tmp.rename(path)
    return work, obs
