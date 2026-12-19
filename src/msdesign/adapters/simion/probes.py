"""Read the retained SIMION probe table in the requested order, in SI."""

from functools import partial
from importlib.resources import files
import json

import numpy as np

from ...invocations.operation import Files, Operation
from ...physics.quantities import array64, immutable
from ..desktop import BoundFiles, EXCLUSIVE_PROCESSES
from .evidence import observe
from .inputs import _absolute, _wire, _write


def sample_pa(scope, executable, field, points_m):
    """Return potential and field in the local PA frame, without a workbench or Fly."""
    from .requests import _command, _digest

    if scope.kind != "read":
        raise PermissionError("读取 PA 须提供只读权限")
    field, executable = _absolute(field), _absolute(executable)
    points = immutable(array64(points_m))
    if field.suffix not in (".pa", ".pa0") or points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("须指定原生 PA 和有序三轴采样坐标")
    bound = BoundFiles(scope.inputs.identify)
    surface = field.with_suffix(".pa-surf")
    script = files(__package__).joinpath("sample.lua").read_text(encoding="ascii")
    key = _digest((bound.identify(executable), bound.identify(field), points, script,
                   bound.identify(surface) if bound.watch(surface) else None))

    def prepare(work):
        _write(work/"sample.lua", script)
        _write(work/"points.lua", "return "+_wire(dict(file=field.as_posix(), points=points)))
        return _command(executable, work, "sample.lua", "points.lua")

    samples = None

    def collect(work):
        nonlocal samples
        samples = read_field_samples(work, points)
        return Files(("process.log", "field_samples.json"))

    op = Operation(method="simion.sample.v1", kind="read", key=key, prepare=prepare, collect=collect,
                   observe=partial(observe, action="sample"), exclusive=EXCLUSIVE_PROCESSES,
                   check_inputs=bound.check, peak_bytes=512*len(points))
    work = scope.send(op)
    return samples if samples is not None else read_field_samples(work, points)


def read_field_samples(work, points_m):
    points = array64(points_m)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("场采样需要有序的三维坐标")
    if (work/"field_samples.json").is_file():
        rows = array64(json.loads((work/"field_samples.json").read_text(encoding="ascii"))["xyz_m_V_Exyz_V_m"])
    else:
        with (work / "field_samples.csv").open(encoding="ascii") as stream:
            if stream.readline().strip() != "x_mm,y_mm,z_mm,potential_v,ex_v_mm,ey_v_mm,ez_v_mm":
                raise ValueError("场采样的列或单位不符")
            rows = np.loadtxt(stream, delimiter=",", ndmin=2, comments=None)
        rows[:, :3] *= 1e-3
        rows[:, 4:] *= 1e3
    if (rows.shape != (len(points), 7) or not np.isfinite(rows).all()
            or not np.allclose(rows[:, :3], points, rtol=0., atol=1e-15)):
        raise ValueError("SIMION 场采样缺失或坐标顺序不符")
    return immutable(rows[:, 3]), immutable(rows[:, 4:])
