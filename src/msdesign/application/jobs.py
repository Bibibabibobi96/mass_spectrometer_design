"""Snapshot editable inputs once. The desktop and Python observe the same controller."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import time
import traceback

from ..execution import background
from ..store.codecs.parameters import read_parameters, write_parameters
from ..store.index import batch_id, has_index
from ..store.assets import identity
from ..store.results import Reference, access, record_result
from ..store.workpoints import LocalResults
from .conditions import Study
from .projects import inputs

_METHOD = "research/1"
_SIMION_ELECTRODES = _METHOD + "/simion-electrodes/5"
_COMSOL_VOLUME = _METHOD + "/comsol-volume-size/2"


def local_defaults():
    from .native import NativeSettings
    return asdict(NativeSettings())


def folders(root):
    return sorted((p.parent for p in (Path(root)/"jobs").glob("*/status.json")),
                  key=lambda p: (p/"status.json").stat().st_mtime_ns, reverse=True)


def snapshot(folder):
    from .projects import open_project
    if status(folder)["state"] == "completed":
        return _read(folder, "input.json", open_project)
    return open_project(Path(folder)/"input.json")


def _read(folder, name, reader):
    ref = Reference(batch_id(folder, require_owner=True), "report", "desktop")
    with access(folder, ref, required=(name,)) as files:
        return reader(next(path for path in files if path.name == name))


def _maps(study):
    if study.action == "voltages":
        return
    for item in (study.electric_map if study.electric == "map" else {}, *study.magnet):
        if item.get("path"):
            path = Path(item["path"]).resolve(strict=True)
            s = path.stat()
            yield [str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def _reference_inputs(study, values):
    """Reset dormant controls only for lookup, keeping ordinary default requests stable."""
    defaults = asdict(Study())
    if study.action == "voltages":
        return dict(defaults, action=study.action, time_s=study.time_s,
                    duration_s=study.duration_s, samples=study.samples)
    inactive = ["bounds_m", "pitch_m", "deflection_m", "surface", "convergence", "mesh_level",
                "field_step_s", "sample_atol_m", "particle_times_s", "recover_field", "accuracy"]
    if study.action == "field":
        inactive.extend(("source", "plane", "duration_s", "max_step_s", "samples", "analysis"))
    elif not study.points_m:
        inactive.append("time_s")
    if study.action != "replay":
        inactive.append("replay")
    if study.electric != "map":
        inactive.append("electric_map")
    if study.electric != "uniform":
        inactive.append("electric_v_m")
    if study.electric != "axial":
        inactive.extend(("axial_groups", "axial_z_m"))
    if study.gas.kind == "vacuum":
        inactive.append("gas")
    elif study.action == "field":
        collision = {k: defaults["gas"][k] for k in ("seed", "sample_group", "cross_section_m2")}
        values = dict(values, gas=dict(values["gas"], **collision))
    return dict(values, **{name: defaults[name] for name in inactive})


def preview(record, settings):
    design, drives, study, search = inputs(record)
    effective = study.resolved(design)
    if study.backend not in ("simion", "comsol", "reference"):
        raise ValueError("Unknown calculation backend")
    if study.action == "voltages" and study.backend != "reference":
        raise ValueError("Use Reference for installed voltages")
    geometry = study.action == "geometry"
    if geometry and (study.backend != "reference" or design is None):
        raise ValueError("Choose Reference and a physical design for geometry studies")
    if study.action == "field" and study.backend != "reference" and (study.magnet or study.gas.kind != "vacuum"):
        raise ValueError("Native electrostatic snapshots require vacuum and no applied magnetic field")
    if study.action in ("trace", "replay") and study.analysis:
        from .signals import check_readout
        check_readout(effective)
    if search:
        from .studies import validate_search
        validate_search(design, drives, study, search)
    magnet = study.action == "magnetostatic"
    if magnet:
        from .native import check_magnet
        check_magnet(study)
    elif not geometry and (study.electric in ("axial", "coaxial", "electrodes") or study.action == "voltages"):
        if design is None or drives is None or not hasattr(drives, "voltages_v"):
            raise ValueError("Complete the electrical assignment first")
    if not (geometry or magnet) and study.action != "voltages" and (study.electric == "electrodes") != (study.backend != "reference"):
        raise ValueError("Electrode solutions require SIMION or COMSOL. Select Reference for supplied fields.")
    paths, options, extras = (), {}, {}
    if study.backend != "reference":
        from .native import NativeSettings, native_files
        installation = NativeSettings(**settings)
        paths = native_files(installation, study)
        options["cores"] = installation.cores
        # A report hit bypasses native input generation, including GEM and mesh settings.
        if study.backend == "comsol":
            options["version"] = installation.version
            if not magnet and study.accuracy:
                extras["method"] = _COMSOL_VOLUME
        else:
            extras["method"] = _SIMION_ELECTRODES
            if study.gas.kind != "vacuum":
                options["steps_per_mfp"] = installation.steps_per_mfp
    def key_for(plan):
        return sha256(json.dumps(plan, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    plan = dict(method=extras.get("method", _METHOD), software=[[str(p), p.stat().st_mtime_ns] for p in paths],
                options=options)
    if geometry:
        plan.update(action=study.action, design=record["design"], search=asdict(search) if search else None)
    elif magnet:
        plan.update(action=study.action, sources=study.magnet, bounds=study.bounds_m, mesh=study.mesh_level)
        if search:
            plan.update(search=asdict(search))
        else:
            extras["solution_key"] = key_for(plan)
        plan.update(points=study.points_m)
    else:
        condition = record["conditions"][record["active"]]
        if not search:
            condition = dict(condition, study=asdict(effective))
        if study.backend == "reference" and not search:
            condition = dict(condition, study=_reference_inputs(effective, condition["study"]))
        plan.update(design=record["design"], settings=condition, maps=list(_maps(study)))
        if study.action in ("trace", "replay") and not search:
            motion = dict(condition, study=dict(condition["study"], analysis={}))
            extras["motion_key"] = key_for(dict(plan, settings=motion))
    key = key_for(plan)
    n = len(effective.source.rows) if effective.source.shape == "table" else effective.source.count
    size = n * study.samples * 64 if study.action in ("trace", "replay") else 0
    return dict(key=key, backend=study.backend, action=study.action, label=record["active"],
                mode=search.mode if search else "single", sample_bytes=size, **extras)


def related(root, info):
    """Find a prior field solution or motion report without opening unrelated data files."""
    for folder in folders(root):
        prior = status(folder)
        if info.get("solution_key") and prior.get("solution_key") == info["solution_key"] and "solution_job" not in prior:
            return folder
        if (info.get("motion_key") and prior.get("motion_key") == info["motion_key"]
                and prior["state"] == "completed"):
            return folder
    return None


def status(folder):
    folder = Path(folder)
    if not (folder/"status.json").exists():
        return dict(state="unconfirmed", message="No controller receipt")
    info = read_parameters(folder/"status.json")
    if info["state"] == "running" and not background.active(*info["owner"]):
        info.update(state="unconfirmed", message="Controller lost. Inspect evidence before any new run.")
    if info["state"] == "queued" and time()-info["updated"] > 120:
        info.update(state="unconfirmed", message="Controller startup not confirmed")
    return info


def result(folder, only=None):
    from ..store.codecs.report import read_report
    folder = Path(folder)
    info = status(folder)
    if info["state"] != "completed":
        raise ValueError("No completed result for this submission")
    return _read(folder, "result.h5", lambda path: read_report(path, only))


def detached_report(path):
    """Load portable data for inspection only. Never infer a project from a nearby file."""
    from ..store.codecs.report import read_report
    path = Path(path).resolve(strict=True)
    if (path.parent/"status.json").exists():
        raise ValueError("Use Jobs to open a managed result")
    data = read_report(path)
    if "metrics" not in data:
        raise ValueError("Expected a study report")
    return data


def review(root, record, settings):
    info = preview(record, settings)
    existing = Path(root)/"jobs"/info["key"][:16]
    prior = existing if existing.exists() else related(root, info)
    if prior and prior != existing and "solution_key" in info and status(prior)["state"] != "completed":
        raise ValueError("Inspect the existing magnetostatic submission before requesting more probes")
    return info, prior


@background.submission()
def start(root, record, settings, *, resume=False, reviewed=None):
    """Submit a local snapshot. An existing attempt is only observed, never retried."""
    from .maintenance import capacity, ensure_root
    info, prior = review(root, record, settings)
    if reviewed is not None and reviewed != (info, prior):
        raise ValueError("Inputs or available jobs changed. Review the submission again.")
    relative = Path("jobs")/info["key"][:16]
    if info["backend"] != "reference" and not (Path(root)/relative).exists():
        from .native import NativeSettings
        if "solution_key" in info and prior:
            info["solution_job"] = prior.name
        if "solution_job" not in info:
            NativeSettings(**settings).check_new_submission(info["backend"], info["action"])
    data = ensure_root(Path(root)).path
    folder = data/relative
    if reviewed and prior == Path(root)/relative and not folder.exists():
        raise ValueError("The selected job is no longer available")
    if resume or not folder.exists():
        if any(status(other)["state"] in {"queued", "running"} for other in folders(data)):
            raise ValueError("A calculation is still active in this data folder. Open Jobs to check its progress.")
        if any(row["exclusive"] for row in capacity(data)):
            raise ValueError("An exclusive space allocation is active. Wait for it to finish before submitting.")
    if resume:
        stopped = status(folder)
        if stopped["state"] != "stopped" or stopped["key"] != info["key"]:
            raise ValueError("Only a clean stop between candidates can be continued")
        if read_parameters(folder/"local.json") != settings:
            raise ValueError("Continue with the original local installation and allowances")
        if "solution_job" in stopped:
            info["solution_job"] = stopped["solution_job"]
        elif "solution_key" in info:
            from .native import NativeSettings
            NativeSettings(**settings).check_new_submission(info["backend"], info["action"])
        (folder/"stop").unlink()
    else:
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            if status(folder).get("key") != info["key"]:
                raise ValueError("The existing job requires inspection")
            return folder, False
        write_parameters(folder/"input.json", record)
        write_parameters(folder/"local.json", settings)
    write_parameters(folder/"status.json", dict(info, state="queued", updated=time()))
    try:
        background.launch(folder)
    except Exception as exc:
        write_parameters(folder/"status.json", dict(info, state="failed", message=str(exc), updated=time()))
        raise
    return folder, True


def stop(folder):
    if status(folder)["state"] in ("queued", "running"):
        (Path(folder)/"stop").touch()


class _RequestedStop(Exception):
    """The controller observed a stop at a safe boundary."""


def work(folder):
    """A stopped scan resumes by replaying completed positions without invoking their solvers."""
    from ..store.codecs.report import read_report, write_report
    from ..execution.space import Growth, Space
    from .simulation import run
    folder = Path(folder).resolve(strict=True)
    info = status(folder)
    if info["state"] != "queued":
        raise RuntimeError("Not an explicitly queued job")
    # A second controller cannot acquire this request, even after an abnormal exit.
    with (folder/"owner").open("x") as lock:
        lock.write(str(background.identity()))
    info.update(owner=background.identity(), completed=0)

    def update(state, **values):
        info.update(state=state, updated=time(), **values)
        write_parameters(folder/"status.json", info)

    def check_stop():
        if (folder/"stop").exists():
            raise _RequestedStop

    try:
        update("running")
        record = read_parameters(folder/"input.json")
        settings = read_parameters(folder/"local.json")
        if preview(record, settings)["key"] != info["key"]:
            raise ValueError("Submitted inputs or local dependencies changed")
        design, drives, study, search = inputs(record)
        native = None
        if study.backend != "reference":
            check_stop()
            from .native import native_session, NativeSettings
            owner, solved = folder, None
            if "solution_job" in info:
                owner = folder.parent/info["solution_job"]
                if owner.resolve().parent != folder.parent or preview(snapshot(owner), settings).get("solution_key") != info["solution_key"]:
                    raise ValueError("Magnetic solution does not match the requested field")
                tasks = result(owner, only=("tasks",))["tasks"]
                solved, = (Path(t["work"]) for t in tasks if t["kind"] == "solve")
                if solved.resolve(strict=True).parent != owner/"native"/"results":
                    raise ValueError("Open the registered solution at its original location")
            native = native_session(owner/"native", NativeSettings(**settings), study, solved=solved)
        trials = set()
        storage = Space()

        def save(path, report):
            size = sum(getattr(v, "nbytes", 0) for v in report.values())
            with storage.writing(path, Growth("report", int(size * 1.1) + 1048576, "estimated")):
                write_report(path, report)

        def collect(report):
            for group in ("preflight_tasks", "tasks"):
                trials.update(Path(t["work"]).name for t in report.get(group, ()))

        if search:
            from .studies import axes, explore, parameters
            names = [a["parameter"] for a in axes(search)]
            calls = LocalResults(folder, "scan", {"inputs": info["key"]},
                                 continue_existing=has_index(folder))

            def evaluate(model, table, conditions):
                check_stop()
                i = info["completed"]
                params = parameters(model, table, conditions)
                value = [params[k] for k in names]
                path = folder/f"sample-{i}.h5"
                recorded = calls.claim(i, {"value": value})
                if recorded is not None:
                    if recorded[1] != tuple(identity(path)):
                        raise ValueError(f"Changed checkpoint at position {i}")
                    data = read_report(path)
                else:
                    data = run(model, table, conditions, native=native)
                    save(path, data)
                    calls.complete(i, identity(path))
                collect(data)
                update("running", completed=i+1, last_value=value)
                return data

            data = explore(design, drives, study, search, native=native, evaluate=evaluate)
        else:
            check_stop()
            data = run(design, drives, study, native=native)
        verified = preview(record, settings)
        if verified["key"] != info["key"]:
            raise ValueError("Local dependencies changed during this calculation")
        save(folder/"result.h5", data)
        collect(data)
        sources = ()
        if trials:
            batch = batch_id(owner/"native")
            sources = tuple(Reference(batch, ident) for ident in sorted(trials))
        record_result(folder, "report", [("desktop", None, ("input.json", "result.h5"))],
                      basis=verified.get("method", _METHOD), sources=sources)
        update("completed", completed=info["completed"] if search else 1)
    except _RequestedStop:
        (folder/"owner").unlink()
        update("stopped")
    except InterruptedError:
        update("unconfirmed", message="Unplanned interruption")
        raise
    except Exception as exc:
        update("failed", message=str(exc) or type(exc).__name__)
        (folder/"failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3 or sys.argv[1] != "--work":
        raise SystemExit("Expected a queued job directory")
    work(sys.argv[2])
