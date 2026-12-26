"""Cartesian scans and bounded local tuning on one immutable baseline."""

from dataclasses import dataclass, is_dataclass, replace
from functools import partial
from itertools import product
from math import prod
from typing import Literal, get_args

import numpy as np
from scipy.spatial.transform import Rotation

from ..analysis.search import local_search
from ..analysis.selection import Assessment, select
from ..assemblies.assembly import Assembly, as_assembly
from ..compute.iteration import iterate
from ..compute.scan import scan
from ..geometry.electrodes import physical_name
from ..geometry.placement import Placement
from ..physics.parameters import parameters as inputs, updated_inputs
from ..physics.quantities import integer, real64
from .simulation import run


Metric = Literal["transmission", "rms_radius_m", "time_span_s", "mean_time_s", "energy_span_ev"]


@dataclass(frozen=True)
class Search:
    parameter: str = "source.energy_ev"
    mode: Literal["sweep", "optimize"] = "sweep"
    values: tuple = (5., 10., 15.)
    lower: float = 1.
    upper: float = 30.
    start: float = 10.
    step: float = 5.
    resolution: float = .5
    limit: int = 16
    metric: Metric = "transmission"
    direction: Literal["min", "max"] = "max"
    minimum_transmission: float = 0.
    extra: tuple = ()
    constraints: tuple = ()


def axes(search):
    """The first axis and any additional axes in request order."""
    fields = ("parameter", "values", "lower", "upper", "start", "step", "resolution")
    required = fields[:2] if search.mode == "sweep" else ("parameter", *fields[2:])
    first = {key: getattr(search, key) for key in fields}
    result = []
    for axis in (first, *search.extra):
        if not isinstance(axis, dict) or not set(required) <= axis.keys() <= set(fields):
            raise ValueError("Each additional axis requires " + ", ".join(required))
        item = {key: axis.get(key) for key in fields}
        if search.mode == "sweep":
            item["values"] = tuple(map(real64, item["values"]))
            if not item["values"]:
                raise ValueError("Specify at least one sweep value per axis")
        result.append(item)
    if len({item["parameter"] for item in result}) != len(result):
        raise ValueError("Select different parameters for each axis")
    return tuple(result)


def _scalars(obj, label, path):
    """Expose independent scalar parameters. An installation edit addresses one occurrence."""
    if isinstance(obj, Assembly):
        for index, mount in enumerate(obj.mounts):
            branch = (*path, "mounts", index)
            name = f"{label}.{mount.name}"
            yield from _scalars(mount.part, name, (*branch, "part"))
            yield from _scalars(mount.placement, name + ".placement", (*branch, "placement"))
    elif isinstance(obj, Placement):
        yield from _components(obj.translation_m, label+".translation_m", (*path, "translation_m"))
        # Absolute parent XYZ angles are not independent at a pitch of ±90 degrees.
        if abs(obj.rotation[2, 0]) < 1.:
            angles = Rotation.from_matrix(obj.rotation).as_euler("xyz")
            yield from _components(angles, label+".rotation_rad", (*path, "rotation"))
    elif is_dataclass(obj):
        for k, value, _ in inputs(obj):
            yield from _scalars(value, f"{label}.{k}", (*path, k))
    elif isinstance(obj, tuple):
        for i, value in enumerate(obj):
            yield from _scalars(value, f"{label}[{i}]", (*path, i))
    elif isinstance(obj, (float, np.floating)):
        yield label, float(obj), path


def _components(values, label, path):
    for i, value in enumerate(values):
        yield f"{label}[{i}]", real64(value), (*path, i)


def _axes(design, drives, study):
    if design is not None:
        yield from _scalars(design, "design", ("design",))
    if drives is not None and study.electric in ("axial", "coaxial", "electrodes"):
        for key, wave in drives.channels.items():
            yield from _scalars(wave, "supply." + physical_name(key), ("supply", key))
    for name in ("mass_u", "energy_ev", "spread_ev", "half_angle_rad", "birth_s", "pulse_s"):
        if name == "mass_u" and study.source.species_name == "electron":
            continue
        if name == "mass_u" or study.source.shape != "table":
            yield "source." + name, real64(getattr(study.source, name)), ("study", "source", name)
    if study.source.shape != "table":
        yield from _components(study.source.center_m, "source.center_m", ("study", "source", "center_m"))
    if study.gas.kind != "vacuum":
        for name in ("temperature_k", "cross_section_m2", "pressure_pa"):
            if name != "pressure_pa" or study.gas.kind == "uniform":
                yield "gas." + name, real64(getattr(study.gas, name)), ("study", "gas", name)
        if study.gas.kind != "uniform":
            yield from _components(study.gas.pressures_pa, "gas.pressures_pa", ("study", "gas", "pressures_pa"))
    if study.action == "replay" and study.replay.capture:
        for name in ("push_v", "pull_v", "shield_v", "delay_cycles"):
            if name in study.replay.capture:
                yield "replay.capture." + name, real64(study.replay.capture[name]), ("capture", name)
    elif study.action == "replay":
        for name in ("delay_s", "voltage_v"):
            yield "replay." + name, real64(getattr(study.replay, name)), ("study", "replay", name)
    if study.electric == "uniform":
        yield from _components(study.electric_v_m, "electric_v_m", ("study", "electric_v_m"))
    for i, item in enumerate(study.magnet):
        if "magnetic_t" in item:
            yield from _components(item["magnetic_t"], f"magnet[{i}].magnetic_t", ("magnet", i, "magnetic_t"))
        for name in ("current_a", "radius_m", "length_m", "magnetization_a_m"):
            if name in item:
                yield f"magnet[{i}].{name}", real64(item[name]), ("magnet", i, name)


def parameters(design, drives, study):
    return {name: value for name, value, _ in _axes(design, drives, study)}


def _indexed(values, i, value):
    items = values.copy() if isinstance(values, np.ndarray) else list(values)
    items[i] = value
    return items if isinstance(items, np.ndarray) else tuple(items)


def _edit(obj, path, value):
    if type(path[-1]) is int:
        parent = obj
        for key in path[:-1]:
            parent = getattr(parent, key) if isinstance(key, str) else parent[key]
        if path[-2] == "rotation":
            angles = Rotation.from_matrix(parent).as_euler("xyz")
            angles[path[-1]] = value
            value = Rotation.from_euler("xyz", angles).as_matrix()
            if abs(value[2, 0]) >= 1. or abs(angles[1]) >= np.pi/2 or max(abs(angles)) > np.pi:
                raise ValueError("Use parent XYZ angles within ±π and pitch strictly inside ±π/2")
        else:
            value = _indexed(parent, path[-1], value)
        path = path[:-1]
    for key in reversed(path):
        value = {key: value}
    return updated_inputs(obj, value)


def candidate(design, drives, study, parameter, value):
    """Build an independent proposal without modifying the shared baseline or active document."""
    matches = [path for name, _, path in _axes(design, drives, study) if name == parameter]
    if len(matches) != 1:
        raise ValueError(f"Select one unambiguous working parameter: {parameter}")
    owner, *path = matches[0]
    value = real64(value)
    if owner == "supply":
        key = path[0]
        drives = drives.updated({key: _edit(drives.channels[key], path[1:], value)})
    elif owner == "design":
        design = _edit(design, path, value)
        if drives is not None and drives.wiring is not None:
            drives = as_assembly(design).wiring().bind(drives.channels)
    elif owner == "study":
        study = _edit(study, path, value)
    elif owner == "capture":
        control = replace(study.replay, capture=study.replay.capture | {path[0]: value})
        study = replace(study, replay=control)
    else:
        sources = list(study.magnet)
        if len(path) == 3:
            value = _indexed(sources[path[0]][path[1]], path[2], value)
        sources[path[0]] = dict(sources[path[0]], **{path[1]: value})
        study = replace(study, magnet=tuple(sources))
    return design, drives, study


def proposal(design, drives, study, search, values):
    """Apply all coordinates to a fresh copy of the same starting point."""
    for axis, value in zip(axes(search), values, strict=True):
        design, drives, study = candidate(design, drives, study, axis["parameter"], value)
    return design, drives, study


def _bounds(search):
    yield "transmission", real64(search.minimum_transmission), 1.
    for condition in search.constraints:
        if (not isinstance(condition, dict) or condition.get("metric") not in get_args(Metric)
                or not condition.keys() <= {"metric", "lower", "upper"}):
            raise ValueError("Identify a beam metric and an inclusive lower or upper limit")
        lo, hi = condition.get("lower"), condition.get("upper")
        if lo is None and hi is None or lo is not None and hi is not None and real64(lo) > real64(hi):
            raise ValueError("Specify one or two consistent limits per metric")
        yield condition["metric"], -np.inf if lo is None else real64(lo), np.inf if hi is None else real64(hi)


def explore(design, drives, study, search, *, native=None, evaluate=None):
    """Keep one candidate's full result for viewing, together with every measured score and tie."""
    if study.action in ("field", "voltages"):
        raise ValueError("Transmission and beam objectives require a tracking study")
    if (search.direction not in ("min", "max") or not 0 <= real64(search.minimum_transmission) <= 1
            or integer(search.limit) < 1 or search.metric not in get_args(Metric)):
        raise ValueError("Choose a beam metric, min/max, a positive budget and a transmission threshold in [0, 1]")
    if evaluate is None:
        evaluate = partial(run, native=native)
    variables, limits = axes(search), tuple(_bounds(search))
    rows, scores = [], []
    best = None

    def measure(point, *, fresh=False):
        nonlocal best
        result = evaluate(*proposal(design, drives, study, search, point))
        metrics = result["metrics"]
        checks = tuple(None if name not in metrics else lo <= metrics[name] <= hi for name, lo, hi in limits)
        score = Assessment("measured", (metrics.get(search.metric),), requirements=checks)
        if score.eligible and (best is None or select((best[0], score), directions=(search.direction,),
                                                      mode="single").front == (1,)):
            best = score, result
        rows.append(dict(value=point[0], values=point, metrics=metrics, eligible=score.eligible, reused_from=None))
        scores.append(score)
        return score

    if search.mode == "sweep":
        values = tuple(axis["values"] for axis in variables)
        if prod(len(set(v)) for v in values) > search.limit:
            raise ValueError("Specify sweep points within the evaluation limit")
        for row in scan(product(*values), measure):
            if row.reused_from is not None:
                rows.append(dict(rows[row.reused_from], reused_from=row.reused_from))
                scores.append(row.result)
        reason = "sweep_completed"
    elif search.mode == "optimize":
        suggest = partial(local_search, bounds=tuple((a["lower"], a["upper"]) for a in variables),
                          start=tuple(a["start"] for a in variables), steps=tuple(a["step"] for a in variables),
                          resolution=tuple(a["resolution"] for a in variables), direction=search.direction)
        reason = iterate(suggest, use="rank", limit=search.limit, measure=measure).reason
    else:
        raise ValueError("Select a sweep or local optimization")
    indices = select(scores, directions=(search.direction,), mode="single").front
    return dict(best[1] if best else {"metrics": {}}, candidates=rows, best_indices=indices,
                search_parameter=search.parameter, search_metric=search.metric,
                search_direction=search.direction, constraints=search.constraints,
                minimum_transmission=search.minimum_transmission,
                search_parameters=tuple(a["parameter"] for a in variables),
                best_values=rows[indices[0]]["values"] if indices else None,
                best_value=rows[indices[0]]["value"] if indices else None, search_reason=reason)
