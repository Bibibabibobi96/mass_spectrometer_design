"""Snapshot editable inputs once. The desktop and Python observe the same controller."""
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
from .projects import inputs

_METHOD = "research/1"


def local_defaults():
    from dataclasses import asdict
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


def preview(record, settings):
    design, drives, study, search = inputs(record)
    if study.backend not in ("simion", "comsol", "reference"):
        raise ValueError("Unknown calculation backend")
    if study.action == "voltages" and study.backend != "reference":
        raise ValueError("Use Reference for installed voltages")
    if search and study.action not in ("trace", "replay"):
        raise ValueError("A transmission study requires particle motion")
    if study.electric in ("axial", "coaxial", "electrodes") or study.action == "voltages":
        if design is None or drives is None or not hasattr(drives, "voltages_v"):
            raise ValueError("Complete the electrical assignment first")
    if study.action != "voltages" and (study.electric == "electrodes") != (study.backend != "reference"):
        raise ValueError("Electrode solutions require SIMION or COMSOL. Select Reference for supplied fields.")
    paths, method = (), {}
    if study.backend != "reference":
        from .native import NativeSettings, native_files
        installation = NativeSettings(**settings)
        paths = native_files(installation, study)
        method["cores"] = installation.cores
        if study.backend == "comsol":
            method["version"] = installation.version
        elif study.gas.kind != "vacuum":
            method["steps_per_mfp"] = installation.steps_per_mfp
    plan = dict(method=_METHOD, design=record["design"], settings=record["conditions"][record["active"]],
                maps=list(_maps(study)), software=[[str(p), Path(p).stat().st_mtime_ns] for p in paths],
                options=method)
    key = sha256(json.dumps(plan, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    n = len(study.source.rows) if study.source.shape == "table" else study.source.count
    size = n * study.samples * 64 if study.action in ("trace", "replay") else 0
    return dict(key=key, backend=study.backend, action=study.action, label=record["active"],
                mode=search.mode if search else "single", sample_bytes=size)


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


@background.submission()
def start(root, record, settings, *, resume=False):
    """Submit a local snapshot. An existing attempt is only observed, never retried."""
    from .maintenance import capacity, ensure_root
    info = preview(record, settings)
    relative = Path("jobs")/info["key"][:16]
    if info["backend"] != "reference" and not (Path(root)/relative).exists():
        from .native import NativeSettings
        NativeSettings(**settings).check_new_submission(info["backend"], info["action"])
    data = ensure_root(Path(root)).path
    folder = data/relative
    if resume or not folder.exists():
        if any(status(other)["state"] in {"queued", "running"} for other in folders(data)):
            raise ValueError("A calculation is still active in this data folder. Open Jobs to check its progress.")
        if any(row["exclusive"] for row in capacity(data)):
            raise ValueError("An exclusive space allocation is active. Wait for it to finish before submitting.")
    if resume:
        if status(folder)["state"] != "stopped" or status(folder)["key"] != info["key"]:
            raise ValueError("Only a clean stop between candidates can be continued")
        if read_parameters(folder/"local.json") != settings:
            raise ValueError("Continue with the original local installation and allowances")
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

    try:
        update("running")
        record = read_parameters(folder/"input.json")
        settings = read_parameters(folder/"local.json")
        if preview(record, settings)["key"] != info["key"]:
            raise ValueError("Submitted inputs or local dependencies changed")
        design, drives, study, search = inputs(record)
        native = None
        if study.backend != "reference":
            from .native import native_session, NativeSettings
            native = native_session(folder/"native", NativeSettings(**settings), study)
        if (folder/"stop").exists():
            raise InterruptedError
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
                if (folder/"stop").exists():
                    raise InterruptedError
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
            data = run(design, drives, study, native=native)
        if preview(record, settings)["key"] != info["key"]:
            raise ValueError("Local dependencies changed during this calculation")
        save(folder/"result.h5", data)
        collect(data)
        sources = ()
        if trials:
            batch = batch_id(folder/"native")
            sources = tuple(Reference(batch, ident) for ident in sorted(trials))
        record_result(folder, "report", [("desktop", None, ("input.json", "result.h5"))],
                      basis=_METHOD, sources=sources)
        update("completed", completed=info["completed"] if search else 1)
    except InterruptedError:
        if not (folder/"stop").exists():
            update("unconfirmed", message="Unplanned interruption")
            raise
        (folder/"owner").unlink()
        update("stopped")
    except Exception as exc:
        update("failed", message=str(exc) or type(exc).__name__)
        (folder/"failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3 or sys.argv[1] != "--work":
        raise SystemExit("Expected a queued job directory")
    work(sys.argv[2])
