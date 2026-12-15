"""从原生回调生成可离线打开的观测。重启后缺少分析只补分析。"""
from uuid import uuid4
from ..store import read_observations, write_observations


def prepare_basis(gem, voltages, *, solver, run, convergence, namespace):
    """按几何、网格、电压、收敛条件和原生程序复用一份空间响应。"""
    key = solver.preparation_key(run.simion, gem, voltages, convergence)
    def prepare(work):
        return solver.prepare_command(run.simion, work, gem, electrode_voltages=voltages,
                                      convergence=convergence)
    def check(work):
        if not (work / "field.pa").stat().st_size:
            raise ValueError("原生求场未得到有效 PA")
    work = run.native("prepare", f"{namespace}/{key}", prepare, validate=check)
    check(work)
    return work / "field.pa"


def trace(source, *, run, key, prepare, tracer, planes, fresh=False, upstream=None):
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
