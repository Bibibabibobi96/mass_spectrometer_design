"""Editable project revisions and explicit, detached deliveries."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from ..assemblies.assembly import as_assembly, design_inputs
from ..geometry.solids import external_members
from ..model_io import Contents, Resource, open_package, pin, save_package
from ..model_io.model import document, restore
from ..store.codecs.parameters import read_parameters, write_parameters
from ..store.portable import member_path
from .conditions import Study


def condition(drives, study, search=None):
    data = asdict(study)
    if study.analysis:
        from .signals import Detector
        settings = Detector(**study.analysis)
        data["analysis"] = asdict(settings) if settings.mode != "off" else {}
    return dict(drives=document(drives) if drives is not None else None, study=data,
                search=asdict(search) if search is not None else None)


def project(design, conditions, active):
    if active not in conditions or not all(isinstance(k, str) and k.strip() for k in conditions):
        raise ValueError("Name each operating condition and select one")
    return dict(format="msdesign-project/1", design=document(design) if design is not None else None,
                conditions=conditions, active=active)


def inputs(record, name=None):
    if record.get("format") != "msdesign-project/1":
        raise ValueError("Unsupported project format")
    design = restore(record["design"]) if record["design"] else None
    item = record["conditions"][record["active"] if name is None else name]
    drives = restore(item["drives"]) if item["drives"] else None
    if drives is not None:
        design_inputs(design, drives)
    search = None
    if item["search"] is not None:
        from .studies import Search
        search = Search(**item["search"])
    return design, drives, Study(**item["study"]), search


def remember(record, name):
    """Keep a named copy of the current inputs without nesting earlier history."""
    history = record.get("revisions", {})
    if not name.strip() or name in history:
        raise ValueError("Enter a new nonempty revision name")
    saved = deepcopy({k: v for k, v in record.items() if k != "revisions"})
    return dict(record, revisions={**history, name: saved})


def recall(record, name):
    history = record["revisions"]
    return dict(deepcopy(history[name]), revisions=history)


def _versions(record):
    yield record
    for name, revision in record.get("revisions", {}).items():
        if not name.strip() or "revisions" in revision:
            raise ValueError("Expected named, independent design revisions")
        yield revision


def _maps(record):
    for revision in _versions(record):
        for item in revision["conditions"].values():
            study = item["study"]
            electric = study.get("electric_map", {})
            if study.get("electric") == "map" or electric.get("path"):
                yield electric, "fixed_v_m"
            for magnet in study.get("magnet", ()):
                if magnet.get("kind") == "map" or magnet.get("path"):
                    yield magnet, "magnetic_t"


def open_project(path):
    data = read_parameters(path)
    _validate(data)
    base = Path(path).resolve().parent
    for item, _ in _maps(data):
        if item.get("path") and not Path(item["path"]).is_absolute():
            target = (base/member_path(item["path"])).resolve()
            if not target.is_relative_to(base):
                raise ValueError("Field map outside the project directory")
            item["path"] = str(target)
    return data


def matches(first, second):
    def active(data):
        return json.dumps((data["design"], data["conditions"][data["active"]]), sort_keys=True)
    return active(first) == active(second)


def _validate(record):
    for revision in _versions(record):
        if revision["active"] not in revision["conditions"]:
            raise ValueError("Select an existing condition")
        for name in revision["conditions"]:
            design, _, settings, _ = inputs(revision, name)
            settings.resolved(design)


def save_project(path, record):
    _validate(record)
    base = Path(path).resolve().parent
    if any(item.get("path") and Path(item["path"]).is_relative_to(base) for item, _ in _maps(record)):
        record = deepcopy(record)
        for item, _ in _maps(record):
            if item.get("path") and Path(item["path"]).is_relative_to(base):
                item["path"] = member_path(Path(item["path"]).relative_to(base).as_posix())
    write_parameters(path, record)


FIELD_KEYS = ("points_m", "field_time_s", "field_model", "electric_v_m", "magnetic_t", "force_field_v_m",
              "potential_v", "electric_v_m_status", "magnetic_t_status", "mesh_edges_m", "grid_faces",
              "density_m3", "flow_m_s", "temperature_k", "work", "tasks", "preflight_tasks", "source_job",
              "source_condition", "trial", "retained_index", "search_parameters", "best_values")


def _snapshot(report, field_only, track_ids):
    """Retain population statistics. The ID selection only limits detailed trajectories."""
    result = {k: v for k, v in report.items() if k not in ("local", "settings", "owner")}
    if field_only:
        if track_ids is not None or not len(result.get("field_time_s", ())):
            raise ValueError("Field delivery requires recorded probes and no trajectory selection")
        result = {k: result[k] for k in FIELD_KEYS if k in result}
        result["metrics"] = {}
    if "work" in result:
        result["trial"] = PureWindowsPath(result.pop("work")).name
    for group in ("tasks", "preflight_tasks"):
        if group in result:
            result[group] = [dict(kind=t["kind"], method=t["method"], reused=t["reused"],
                                  trial=PureWindowsPath(t.get("work") or t["trial"]).name) for t in result[group]]
    if track_ids is not None:
        import numpy as np
        from ..physics.quantities import int64
        ids = tuple(map(int64, track_ids))
        if not ids or len(set(ids)) != len(ids) or not np.isin(ids, result.get("particle_id", ())).all():
            raise ValueError("Select distinct IDs present in the recorded trajectories")
        keep = np.isin(result["particle_id"], ids)
        offsets = np.r_[0, np.cumsum(keep)]
        paths = offsets[result["track_paths"]]
        result["track_paths"] = paths[paths[:, 0] < paths[:, 1]]
        for key in ("particle_id", "time_s", "position_m", "velocity_m_s"):
            result[key] = result[key][keep]
        result["trajectory_ids"] = ids
    return result


def _selection(record, names, search):
    conditions = record["conditions"]
    selected = {name: {k: deepcopy(conditions[name][k]) for k in ("study", "drives", "search")} for name in names}
    active = record["active"] if record["active"] in selected else next(iter(selected))
    for item in selected.values():
        study = item["study"]
        if study.get("electric") != "map":
            study["electric_map"] = {}
        if not search:
            item["search"] = None
    data = dict(format=record["format"], design=record["design"], conditions=selected, active=active)
    if "spectra" in record:
        data["spectra"] = record["spectra"]
    return data


def _steps(record):
    for data in _versions(record):
        if data["design"]:
            for _, body in as_assembly(restore(data["design"])).body_members:
                for part in external_members(body.shape):
                    if "/" in member_path(part.source_id):
                        raise ValueError("Use a portable STEP source name")
                    yield (part.source_id, part.version), f"steps/{part.version}.step"


def _check_map(path, item, quantity, checked):
    from ..store.codecs.grids import read_grid
    spec = (path, item["frame"], item["basis"], quantity)
    if spec not in checked:
        read_grid(path, frame=item["frame"], basis=item["basis"], quantity=quantity, region=(slice(2),)*3)
        checked.add(spec)


def save_bundle(path, record=None, *, names=None, include_search=True, include_revisions=False,
                steps=None, report=None, field_only=False, track_ids=None):
    """Send selected conditions with their design, just the design (names=()), or a report alone."""
    files, refs, maps, checked = {}, {}, {}, set()

    def attach(name, source):
        files[name] = source
        refs[name] = pin(source, name=name, revision="1")

    with TemporaryDirectory(dir=Path(path).parent) as tmp:
        if record is not None:
            names = tuple(record["conditions"]) if names is None else tuple(names)
            if names:
                if report and report.get("source_condition") and report["source_condition"] not in names:
                    raise ValueError("Include the report's original condition or send the report separately")
                data = _selection(record, names, include_search)
                if include_revisions:
                    data["revisions"] = {k: _selection(v, v["conditions"], include_search)
                                         for k, v in record.get("revisions", {}).items()}
                for item, quantity in _maps(data):
                    source = Path(item["path"]).resolve(strict=True)
                    _check_map(source, item, quantity, checked)
                    if source not in maps:
                        maps[source] = f"maps/{len(maps)+1}.h5"
                        attach(maps[source], source)
                    item["path"] = maps[source]
                name = "study.msproj.json"
                save_project(Path(tmp)/name, data)
            else:
                if record["design"] is None or include_revisions:
                    raise ValueError("Choose one design or select conditions to include revisions")
                data = dict(design=record["design"])
                name = "design.msd.json"
                write_parameters(Path(tmp)/name, record["design"])
            attach(name, Path(tmp)/name)
            for key, name in dict(_steps(data)).items():
                if not steps or key not in steps:
                    raise ValueError(f"Reconnect STEP source {key[0]} ({key[1]})")
                source = Path(steps[key])
                refs[name] = Resource(name, "STEP", source.stat().st_size, key[1])
                files[name] = source
        if report is not None:
            from ..store.codecs.report import write_report
            source = Path(tmp)/"result.h5"
            write_report(source, _snapshot(report, field_only, track_ids))
            attach(source.name, source)
        save_package(path, Contents(refs), files=files)


def open_bundle(path, target):
    """Verify a delivery before publishing in a new directory. No jobs or local settings are installed."""
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)/"delivery"
        contents, missing = open_package(path, extract_to=stage)
        if missing or not isinstance(contents, Contents) or any(
                not isinstance(ref, Resource) or ref.name != k for k, ref in contents.items.items()):
            raise ValueError("Expected a complete project delivery")
        refs = contents.items
        selected = refs.keys() & {"study.msproj.json", "design.msd.json", "result.h5"}
        if not selected or {"study.msproj.json", "design.msd.json"} <= selected:
            raise ValueError("Expected one project, design or report")
        files = {name: target/name for name in selected}
        steps, checked = {}, set()
        if "study.msproj.json" in selected:
            data = read_parameters(stage/"study.msproj.json")
            for item, quantity in _maps(data):
                name = item["path"]
                if name not in refs or not name.startswith("maps/") or not name.endswith(".h5"):
                    raise ValueError("Expected an included relative field map")
                _check_map(stage/name, item, quantity, checked)
                selected.add(name)
            _validate(data)
        elif "design.msd.json" in selected:
            data = dict(design=read_parameters(stage/"design.msd.json"))
        else:
            data = dict(design=None)
        for key, name in _steps(data):
            if name not in refs or refs[name].sha256 != key[1]:
                raise ValueError(f"Missing or mismatched STEP source {key[0]}")
            steps[key] = target/name
            selected.add(name)
        if selected != refs.keys():
            raise ValueError("Unexpected project attachments")
        stage.rename(target)
    return files, steps
