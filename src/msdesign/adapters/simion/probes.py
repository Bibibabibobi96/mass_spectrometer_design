"""Read the retained SIMION probe table in the requested order, in SI."""

from functools import partial
from importlib.resources import files
import json

import numpy as np

from ...invocations.operation import Files, Growth, Operation
from ...physics.quantities import array64, immutable
from ..desktop import BoundFiles, EXCLUSIVE_PROCESSES
from .evidence import observe
from .inputs import _absolute, _wire, _write


def sample_pa(scope, executable, field, points_m, *, voltages_v=None):
    """Return potential and field in the local PA frame, without a workbench or Fly."""
    from .requests import _command, _digest, _electrodes, _family, numbered_voltages

    if scope.kind != "read":
        raise PermissionError("Reading PA requires read access")
    field, executable = _absolute(field), _absolute(executable)
    points = immutable(array64(points_m))
    if field.suffix not in (".pa", ".pa0") or points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Specify native PA and ordered XYZ coordinates")
    bound = BoundFiles(scope.inputs.identify)
    surface = field.with_suffix(".pa-surf")
    script = files(__package__).joinpath("sample.lua").read_text(encoding="ascii")
    cfg = dict(file=field.as_posix(), points=points)
    mapping = None
    family = (field,)
    if voltages_v is not None:
        family = _family(field)
        meta, groups = _electrodes(field, family)
        if "directions" in meta:
            raise ValueError("Independent voltages require individual responses")
        mapping = bound.identify(field.with_suffix(".json"))
        cfg["voltages"] = numbered_voltages(groups, voltages_v)
    protected = family + ((surface,) if bound.watch(surface) else ())
    key = _digest((bound.identify(executable), cfg, mapping, script, tuple(map(bound.identify, protected))))

    def check():
        bound.check()
        if mapping is not None and _family(field) != family:
            raise ValueError("Native response files changed")

    def prepare(work):
        _write(work/"sample.lua", script)
        _write(work/"points.lua", "return "+_wire(cfg))
        return _command(executable, work, "sample.lua", "points.lua")

    samples = None

    def collect(work):
        nonlocal samples
        samples = read_field_samples(work, points)
        return Files(("process.log", "points.lua", "field_samples.json"))

    op = Operation(method="simion.sample.v1", kind="read", key=key, prepare=prepare, collect=collect,
                   observe=partial(observe, action="sample"), exclusive=EXCLUSIVE_PROCESSES,
                   check_inputs=check, inputs=bound.identities, read_only=protected,
                   scale=_digest((bound.identify(executable), script, len(points))),
                   growth=(Growth("Probe input and JSON", len(script)+512*len(points)+4096, "estimated"),))
    work = scope.send(op)
    return samples if samples is not None else read_field_samples(work, points)


def read_field_samples(work, points_m):
    points = array64(points_m)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Field samples require ordered 3D coordinates")
    rows = array64(json.loads((work/"field_samples.json").read_text(encoding="ascii"))["xyz_m_V_Exyz_V_m"])
    if (rows.shape != (len(points), 7) or not np.isfinite(rows).all()
            or not np.allclose(rows[:, :3], points, rtol=0., atol=1e-15)):
        raise ValueError("Missing or reordered SIMION field samples")
    return immutable(rows[:, 3]), immutable(rows[:, 4:])
