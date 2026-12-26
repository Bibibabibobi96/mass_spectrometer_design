"""Cartesian scans and bounded local tuning on one immutable baseline."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, is_dataclass, replace
from functools import partial
from itertools import product
from math import prod
from typing import Literal, get_args
from urllib.parse import quote

import numpy as np
from scipy.spatial.transform import Rotation

from ..analysis.search import local_search
from ..analysis.selection import Assessment, meets_limit, select
from ..analysis.spectra import peaks
from ..analysis.spectra.calibration import equivalent_resolution
from ..assemblies.assembly import Assembly, as_assembly
from ..compute.iteration import iterate
from ..compute.scan import scan
from ..fields.drive import PulseDrive, RFDrive, Ramp, SampledDrive, StaticDrive
from ..geometry.electrodes import physical_name
from ..geometry.placement import Placement
from ..physics.parameters import parameters as inputs, updated_inputs
from ..physics.quantities import integer, real64, uniform_step
from .diagnostics import capture_fraction
from .signals import calibrate, waveform
from .simulation import run


Metric = Literal["transmission", "final_transmission", "rms_radius_m", "time_span_s", "mean_time_s", "energy_span_ev",
                 "capture_fraction", "resolving_power", "size_x_m", "size_y_m", "size_z_m",
                 "overall_size_m", "max_abs_voltage_v"]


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
    objectives: tuple = ()
    tof_references: tuple = ()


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


def _axis_key(name):
    # Dots and brackets delimit path segments, even inside an installed name.
    return quote(name, safe="").replace(".", "%2E")


def _scalars(obj, label, path, names=None):
    """Expose independent scalar parameters. An installation edit addresses one occurrence."""
    if isinstance(obj, Assembly):
        for index, mount in enumerate(obj.mounts):
            branch = (*path, "mounts", index)
            name = f"{label}.{_axis_key(mount.name)}"
            yield from _scalars(mount.part, name, (*branch, "part"))
            yield from _scalars(mount.placement, name + ".placement", (*branch, "placement"))
    elif isinstance(obj, Placement):
        yield from _components(obj.translation_m, label+".translation_m", (*path, "translation_m"))
        # Absolute parent XYZ angles are not independent at a pitch of ±90 degrees.
        if abs(obj.rotation[2, 0]) < 1.:
            angles = Rotation.from_matrix(obj.rotation).as_euler("xyz")
            yield from _components(angles, label+".rotation_rad", (*path, "rotation"))
    elif is_dataclass(obj):
        for k, value, info in inputs(obj):
            sweep = info.get("sweep", True)
            if not sweep:
                continue
            keys = info["axis_names"](value) if "axis_names" in info else None
            child = (*path, k)
            scalars = _scalars(value, f"{label}.{k}", child, keys)
            if sweep is True:
                yield from scalars
            else:
                for axis in scalars:
                    if sweep(obj, axis[2][len(child):]):
                        yield axis
    elif isinstance(obj, tuple):
        # A named row can also describe its columns. Numeric indices stay in the edit path.
        keys = names if names is not None else (None,)*len(obj)
        for i, (key, value) in enumerate(zip(keys, obj, strict=True)):
            name, columns = key if isinstance(key, tuple) else (key, None)
            suffix = f"[{i}]" if name is None else f".{_axis_key(name)}"
            yield from _scalars(value, label+suffix, (*path, i), columns)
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


def _available(design, drives, study):
    result = {}
    for name, value, path in _axes(design, drives, study):
        if name in result:
            raise ValueError(f"Ambiguous parameter: {name}")
        result[name] = value, path
    return result


def parameters(design, drives, study):
    return {k: v for k, (v, _) in _available(design, drives, study).items()}


def _edit(obj, edits):
    """Rebuild each affected object once, validating its final dimensions together."""
    changes = {}
    rotations = []
    for path, value in edits.items():
        node, parent = changes, obj
        for k in path[:-1]:
            part = getattr(parent, k) if isinstance(k, str) else parent[k]
            if k not in node:
                if isinstance(parent, Placement) and k == "rotation":
                    node[k] = Rotation.from_matrix(part).as_euler("xyz")
                    rotations.append(node)
                else:
                    node[k] = part.copy() if isinstance(part, np.ndarray) else {}
            node, parent = node[k], part
        node[path[-1]] = value
    for node in rotations:
        angles = node["rotation"]
        matrix = Rotation.from_euler("xyz", angles).as_matrix()
        if abs(matrix[2, 0]) >= 1. or abs(angles[1]) >= np.pi/2 or max(abs(angles)) > np.pi:
            raise ValueError("Use parent XYZ angles within ±π and pitch strictly inside ±π/2")
        node["rotation"] = matrix
    return updated_inputs(obj, changes)


def _apply(design, drives, study, available, point):
    parts, waves, conditions = {}, defaultdict(dict), {}
    for name, raw in point:
        if name not in available:
            raise ValueError(f"Select an available working parameter: {name}")
        _, (owner, *keys) = available[name]
        path, value = tuple(keys), real64(raw)
        if owner == "design":
            parts[path] = value
        elif owner == "supply":
            waves[path[0]][path[1:]] = value
        elif owner == "study":
            conditions[path] = value
        elif owner == "capture":
            control = replace(study.replay, capture=study.replay.capture | {path[0]: value})
            study = replace(study, replay=control)
        else:
            sources = list(study.magnet)
            i, key = path[:2]
            if len(path) == 3:
                values = list(sources[i][key])
                values[path[2]] = value
                value = tuple(values)
            sources[i] = sources[i] | {key: value}
            study = replace(study, magnet=tuple(sources))
    if parts:
        design = _edit(design, parts)
    if waves:
        drives = drives.updated({k: _edit(drives.channels[k], edits) for k, edits in waves.items()})
    if parts and drives is not None and drives.wiring is not None:
        drives = as_assembly(design).wiring().bind(drives.channels)
    return design, drives, _edit(study, conditions) if conditions else study


def candidate(design, drives, study, parameter, value):
    """Build an independent proposal without modifying the shared baseline or active document."""
    return _apply(design, drives, study, _available(design, drives, study), [(parameter, value)])


def proposal(design, drives, study, search, values):
    """Resolve all coordinates from one baseline before constructing the candidate."""
    point = zip((a["parameter"] for a in axes(search)), values, strict=True)
    return _apply(design, drives, study, _available(design, drives, study), point)


def _bounds(minimum_transmission, constraints):
    if minimum_transmission > 0:
        yield "transmission", real64(minimum_transmission), np.inf
    for condition in constraints:
        if (not isinstance(condition, dict) or condition.get("metric") not in get_args(Metric)
                or not condition.keys() <= {"metric", "lower", "upper"}):
            raise ValueError("Identify a beam metric and an inclusive lower or upper limit")
        lo, hi = condition.get("lower"), condition.get("upper")
        if lo is None and hi is None or lo is not None and hi is not None and real64(lo) > real64(hi):
            raise ValueError("Specify one or two consistent limits per metric")
        yield condition["metric"], -np.inf if lo is None else real64(lo), np.inf if hi is None else real64(hi)


def _objectives(search):
    items = (dict(metric=search.metric, direction=search.direction), *search.objectives)
    if len(items) > 1 and search.mode != "sweep":
        raise ValueError("Choose a sweep for Pareto comparison. Local tuning requires one objective.")
    for row in items:
        if (not isinstance(row, dict) or row.keys() != {"metric", "direction"}
                or row["metric"] not in get_args(Metric) or row["direction"] not in ("min", "max")):
            raise ValueError("Specify a metric and min or max for each objective")
    if len(set(row["metric"] for row in items)) != len(items):
        raise ValueError("Choose a different metric for each objective")
    return items


def _max_voltage(drives, study, result):
    """Certify the installed absolute group peak. Never use a sampled RF maximum."""
    if not drives or not drives.groups or study.electric not in ("axial", "coaxial", "electrodes"):
        return None
    waves = tuple(drives.channels.values())
    if study.action == "replay":
        if study.replay.capture or not all(isinstance(d, StaticDrive) for d in waves):
            return None
        key = next(k for k in drives.channels if physical_name(k) == study.replay.channel)
        after = drives.updated({key: StaticDrive(study.replay.voltage_v)})
        return max(abs(v) for table in (drives, after) for v in table.voltages_v(0.).values())
    if all(isinstance(d, (StaticDrive, RFDrive)) for d in waves):
        rf = {k: d for k, d in drives.channels.items() if isinstance(d, RFDrive)}
        if not rf:
            return max(map(abs, drives.voltages_v(0.).values()))
        if any(d.stop_s is not None or type(d.amplitude_v) is not float or type(d.frequency_hz) is not float
               or d.period_s > study.duration_s for d in rf.values()):
            return None
        # Each group sees at most one complete, constant carrier. Both extrema are attained.
        peak = 0.
        for group in drives.groups:
            output = drives.for_groups((group,))
            carriers = rf.keys() & output.channels.keys()
            if len(carriers) > 1:
                return None
            for sign in (-1, 1):
                setting = output.updated({k: StaticDrive(sign*rf[k].amplitude_v) for k in carriers})
                peak = max(peak, abs(setting.voltages_v(0.)[group]))
        return peak
    if not all(isinstance(d, (StaticDrive, PulseDrive, SampledDrive))
               or isinstance(d, Ramp) and d.shape == "linear" for d in waves):
        return None
    start = float(min(result["birth_time_s"]))
    end = start + study.duration_s
    knots = [x for x in drives.breaks_s if start < x <= end]
    t = np.unique(np.r_[start, end, knots, np.nextafter(knots, -np.inf)])
    return max(float(np.max(abs(series))) for series in drives.series_v(t).values())


def _resolution(result, references):
    """One isolated pre-discriminator voltage peak on an explicitly shared TOF calibration."""
    info = result.get("signal_info", {})
    if info.get("scope") != "hardware" or not references:
        return None
    uniform_step(result["signal_s"], period=info["detector"]["sample_s"])
    flight = waveform(result, triggered=True)
    if np.count_nonzero((flight.x >= references[0][0]) & (flight.x <= references[-1][0])) < 3:
        return None
    mass, _ = calibrate(flight, references, polarity=info["polarity"])
    peak = peaks.measure(mass, background=0., max_gap=np.max(np.diff(mass.x))).half
    if peak is not None:
        return equivalent_resolution(value=peak.mode, slope=1., width=peak.fwhm)


def _metrics(design, drives, study, result, wanted, references):
    metrics = dict(result["metrics"])
    if "selected_ids" in result:
        metrics["capture_fraction"] = capture_fraction(result)
    if design is not None and any(k.endswith("size_m") or k.startswith("size_") for k in wanted):
        assembly = as_assembly(design)
        try:
            envelope = assembly.envelope_m
        except ValueError:
            envelope = None  # A missing bound invalidates the entire installed envelope.
        if envelope is not None:
            size = envelope[1]-envelope[0]
            metrics.update(zip(("size_x_m", "size_y_m", "size_z_m"), map(float, size), strict=True))
            metrics["overall_size_m"] = float(max(size))
    if "max_abs_voltage_v" in wanted:
        metrics["max_abs_voltage_v"] = _max_voltage(drives, study, result)
    if "resolving_power" in wanted:
        metrics["resolving_power"] = _resolution(result, references)
    return {key: value for key, value in metrics.items() if value is not None}


def _suggest(variables, direction):
    return partial(local_search, bounds=tuple((a["lower"], a["upper"]) for a in variables),
                   start=tuple(a["start"] for a in variables), steps=tuple(a["step"] for a in variables),
                   resolution=tuple(a["resolution"] for a in variables), direction=direction)


def validate_search(design, drives, study, search):
    """Check a complete parameter study without launching a candidate or opening a field map."""
    if study.action not in ("trace", "replay"):
        raise ValueError("Transmission and beam objectives require a tracking study")
    if not 0 <= real64(search.minimum_transmission) <= 1 or integer(search.limit) < 1:
        raise ValueError("Choose a positive budget and a transmission threshold in [0, 1]")
    variables, limits = axes(search), tuple(_bounds(search.minimum_transmission, search.constraints))
    objectives = _objectives(search)
    available = _available(design, drives, study)
    for variable in variables:
        if variable["parameter"] not in available:
            raise ValueError(f"Select an available, unique variable in this study. Check {variable['parameter']}")
    if search.mode == "sweep":
        if prod(len(set(a["values"])) for a in variables) > search.limit:
            raise ValueError("Specify sweep points within the evaluation limit")
    elif search.mode == "optimize":
        _suggest(variables, search.direction)({})
    else:
        raise ValueError("Select a sweep or local optimization")
    wanted = {row["metric"] for row in objectives} | {key for key, _, _ in limits}
    if "capture_fraction" in wanted and not (study.action == "replay" and study.replay.capture):
        raise ValueError("Capture fraction requires a replay with a capture region")
    if "max_abs_voltage_v" in wanted and (not drives or study.electric not in ("axial", "coaxial", "electrodes")):
        raise ValueError("Peak group voltage requires an installed drive table used for this field")
    if design is None and any(k.endswith("size_m") or k.startswith("size_") for k in wanted):
        raise ValueError("An installed envelope requires a physical design")
    if "resolving_power" in wanted:
        if study.analysis.get("mode") not in ("counts", "adc"):
            raise ValueError("Resolving power requires individual pulses and a trigger in Detection")
        refs = tuple((real64(t), real64(m)) for t, m in search.tof_references)
        if (len(refs) < 2 or min(m for _, m in refs) <= 0 or
                any(a >= b or x >= y for (a, x), (b, y) in zip(refs, refs[1:]))):
            raise ValueError("Supply increasing flight time and m/z references for a shared single-path calibration")
    return variables, limits, objectives, wanted, available


def _assessment(metrics, objectives, limits, errors=None):
    """Screen observed values or compare with explicit, externally established bounds."""
    names = tuple(row["metric"] for row in objectives)
    values = tuple(metrics.get(k) for k in names)
    if errors is None:
        checks = tuple(None if k not in metrics else lo <= metrics[k] <= hi for k, lo, hi in limits)
        return Assessment("measured", values, requirements=checks)
    checks = []
    for k, lo, hi in limits:
        for direction, bound in (("min", lo), ("max", hi)):
            if np.isfinite(bound):
                checks.append(None if k not in metrics or k not in errors else
                              meets_limit(metrics[k], direction=direction, limit=bound, error=errors[k]))
    if False in checks:
        return Assessment("measured", values, requirements=checks)
    if not all(k in errors for k in names):
        return Assessment("unverified", reason="Missing objective error bound")
    bounds = tuple(errors[k] for k in names)
    return Assessment("measured", values, requirements=checks, errors=bounds)


def reassess(report, *, absolute_errors):
    """Review recorded candidates offline. Key bounds by parameter tuple, then by metric.

    Missing bounds leave a decision open. Duplicate points share the same evidence.
    A front among verified candidates does not rule out pending candidates.
    """
    if not report.get("objectives") or not {"candidates", "minimum_transmission", "constraints"} <= report.keys():
        raise ValueError("Review requires recorded candidates, objectives and constraints")
    rows, objectives = report["candidates"], report["objectives"]
    limits = tuple(_bounds(report["minimum_transmission"], report["constraints"]))
    points = [tuple(row["values"]) for row in rows]
    if not isinstance(absolute_errors, Mapping) or absolute_errors.keys() - set(points):
        raise ValueError("Error bounds reference an unknown candidate")
    used = {o["metric"] for o in objectives} | {k for k, _, _ in limits}
    for bounds in absolute_errors.values():
        if (not isinstance(bounds, Mapping) or bounds.keys() - used
                or any(real64(value) < 0 for value in bounds.values())):
            raise ValueError("Supply nonnegative bounds for the stated objectives and constraints")
    scores = [_assessment(row["metrics"], objectives, limits, absolute_errors.get(point, {}))
              for row, point in zip(rows, points, strict=True)]
    return select(scores, directions=tuple(o["direction"] for o in objectives), mode="pareto")


def explore(design, drives, study, search, *, native=None, evaluate=None):
    """Keep one candidate's full result for viewing, together with every measured score and tie."""
    variables, limits, objectives, wanted, available = validate_search(design, drives, study, search)
    directions = tuple(row["direction"] for row in objectives)
    if evaluate is None:
        evaluate = partial(run, native=native)
    rows, scores = [], []
    best = None
    names = tuple(axis["parameter"] for axis in variables)

    def measure(point, *, fresh=False):
        nonlocal best
        candidate_inputs = _apply(design, drives, study, available, zip(names, point, strict=True))
        result = evaluate(*candidate_inputs)
        metrics = _metrics(*candidate_inputs, result, wanted, search.tof_references)
        score = _assessment(metrics, objectives, limits)
        # Keep one full report in memory. The first lexicographic maximum is always on the exact front.
        if score.eligible and (best is None or select((scores[best[0]], score), directions=directions,
                                                      mode="priority").front == (1,)):
            best = len(rows), dict(result, metrics=metrics)
        rows.append(dict(value=point[0], values=point, metrics=metrics, eligible=score.eligible, reused_from=None))
        scores.append(score)
        return score

    if search.mode == "sweep":
        values = tuple(axis["values"] for axis in variables)
        for row in scan(product(*values), measure):
            if row.reused_from is not None:
                rows.append(dict(rows[row.reused_from], reused_from=row.reused_from))
                scores.append(row.result)
        reason = "sweep_completed"
    else:
        suggest = _suggest(variables, search.direction)
        reason = iterate(suggest, use="rank", limit=search.limit, measure=measure).reason
    indices = select(scores, directions=directions, mode="pareto").front
    retained = best[0] if best else None
    return dict(best[1] if best else {"metrics": {}}, candidates=rows, best_indices=indices,
                retained_index=retained, objectives=objectives, tof_references=search.tof_references,
                search_parameter=search.parameter, search_metric=search.metric,
                search_direction=search.direction, constraints=search.constraints,
                minimum_transmission=search.minimum_transmission,
                search_parameters=tuple(a["parameter"] for a in variables),
                best_values=rows[retained]["values"] if best else None,
                best_value=rows[retained]["value"] if best else None, search_reason=reason)
