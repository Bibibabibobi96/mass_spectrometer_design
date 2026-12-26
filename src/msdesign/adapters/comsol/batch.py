"""Compile COMSOL Java, prepare batches and deliver native models."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import partial
from importlib.resources import files
from pathlib import Path

from ...invocations.operation import Evidence, Files, Growth, Operation, Submission
from ..desktop import BoundFiles, EXCLUSIVE_PROCESSES, desktop_copy
from .properties import write_settings

_CORES = 2


@dataclass(frozen=True)
class Batch:
    argv: tuple[str, ...]
    cwd: Path
    result: Path
    log: Path
    model: Path | None


def compile_request(bin_dir, *, version, source_name, identify):
    """Identify the compiler and exact source before reserving any workspace."""
    compiler = (Path(bin_dir) / "comsolcompile.exe").resolve(strict=True)
    if not any(name == source_name for name, _ in _RESULTS):
        raise ValueError("Unknown COMSOL Java entry")
    java, bytecode = f"{source_name}.java", f"{source_name}.class"
    source = files(__package__).joinpath(java).read_bytes()
    signature = hashlib.sha256(source)
    bound = BoundFiles(identify)
    signature.update(f"{version}\n{compiler}\n{bound.identify(compiler)}".encode())

    def prepare(work):
        (work/java).write_bytes(source)
        return compiler, work/java

    def collect(work):
        with (work/bytecode).open("rb") as stream:
            if stream.read(4) != bytes.fromhex("cafebabe") or (work/java).read_bytes() != source:
                raise ValueError("COMSOL compilation produced no usable class")
        return Files((java, bytecode))

    return Operation(method=f"comsol.compile.{source_name}.v1", kind="compile", key=signature.hexdigest(),
                     growth=(Growth("Java source", len(source)), Growth("Compiler output", 1 << 20, "estimated")),
                     scale=signature.hexdigest(),
                     prepare=prepare, observe=partial(_observe, operation="compile"),
                     collect=collect, exclusive=EXCLUSIVE_PROCESSES, check_inputs=bound.check, inputs=bound.identities)


def compiled_class(scope: Submission, bin_dir, version, source_name):
    op = compile_request(bin_dir, version=version, source_name=source_name, identify=scope.inputs.identify)
    return scope.send(op) / f"{source_name}.class"


def batch_key(bin_dir, bytecode, version, operation, parameters, *, identify, input_identity=None):
    executable = (Path(bin_dir) / "comsolbatch.exe").resolve(strict=True)
    parts = (operation, version, identify(bytecode), (str(executable), identify(executable)),
             parameters, input_identity)
    return hashlib.sha256(json.dumps(parts, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _settings(work, operation, *alternatives):
    lines = (work/"input.properties").read_text(encoding="ascii").splitlines()
    settings = dict(line.split("=", 1) for line in lines)
    if len(settings) != len(lines) or settings.get("operation") not in (operation, *alternatives):
        raise ValueError("COMSOL operation mismatch")
    return settings


def _loads_model(operation):
    return operation not in ("geometry-build", "plate-solve", "drive-solve", "magnetic-solve", "compile")


def _observe(work, code, *, operation):
    """Only stdout counts starts. batch.log echoes some of the same messages."""
    log = work/"process.log"
    lines = log.read_bytes().splitlines() if log.is_file() else []
    start, end = b"MSDESIGN_COMSOL_SOLVE_START", b"MSDESIGN_COMSOL_COMPLETE"
    load, save = b"MSDESIGN_COMSOL_LOAD_NS=", b"MSDESIGN_COMSOL_SAVED="
    events = [line for line in lines if line in (start, end) or line.startswith((load, save))]
    count = events.count(start)
    # A native solver can emit an internal error and still save, print COMPLETE and exit zero.
    if any(line.lstrip().lower().startswith(b"internal error") for line in lines):
        return Evidence(False, "solve", count) if count else Evidence(False)
    if operation == "compile" and not count:
        return Evidence(code == 0 and not events)
    loaded = _loads_model(operation)
    valid = not loaded or bool(events) and events[0].removeprefix(load).isdigit()
    events = events[int(loaded):]
    if not operation.endswith("-solve"):
        if count:
            return Evidence(False, "solve", count)
        return Evidence(valid and events == [end])
    model = next(n for (_, action), (_, names) in _RESULTS.items()
                 if action == operation for n in names if n.endswith(".mph"))
    expected = [start, save + model.encode("ascii")]
    saved = ()
    if valid and events in (expected, [*expected, end]):
        saved = (model, "input.properties", "process.log")
    return Evidence(bool(saved) and events[-1] == end, "solve", count or None, saved)


# One source of truth for the Java entry, metered action and required result files.
# The first file is Batch.result. TerminalRun and ParticleRun give different particle reads.
_RESULTS = {
    ("MagneticRun", "magnetic-solve"): ("solve", ("magnetic.json", "magnetic.mph")),
    ("MagneticRun", "magnetic-read"): ("read", ("magnetic.json",)),
    ("ModelRun", "model-copy"): ("prepare", ("copy.mph",)),
    ("ModelRun", "design-copy"): ("prepare", ("design.mph",)),
    ("CoupledRun", "coupled-solve"): ("solve", ("coupled.json", "coupled.mph")),
    ("CoupledRun", "coupled-read"): ("read", ("coupled.json",)),
    ("DriveRun", "electrode-solve"): ("solve", ("drive.json", "drive.mph")),
    ("DriveRun", "electrode-read"): ("read", ("drive.json",)),
    ("DriveRun", "field-read"): ("read", ("drive.json",)),
    ("DriveRun", "static-solve"): ("solve", ("static.json", "static.mph")),
    ("DriveRun", "static-read"): ("read", ("static.json",)),
    ("DriveRun", "drive-solve"): ("solve", ("drive.json", "drive.mph")),
    ("DriveRun", "drive-read"): ("read", ("drive.json",)),
    ("PlateRun", "plate-solve"): ("solve", ("plate.json", "plate.mph")),
    ("PlateRun", "plate-read"): ("read", ("plate.json",)),
    ("ParticleRun", "particle-read"): ("read", ("particles.jsonl", "particles-info.json")),
    ("GeometryRun", "geometry-build"): ("prepare", ("geometry.json", "geometry.mph")),
    ("GeometryRun", "geometry-read"): ("read", ("geometry.json",)),
    ("TerminalRun", "particle-solve"): ("solve", ("particles.mph",)),
    ("TerminalRun", "particle-read"): ("read", ("terminal.json",)),
}


def derive_model(scope, bin_dir, version, model, *, design_only, optimize, space_bytes=None):
    """Request a new native save, separately from copying an existing model or running a study."""
    if type(design_only) is not bool or optimize not in ("speed", "size"):
        raise ValueError("Specify design-only flag and optimize for speed or size")
    if version != "6.4.0.293":
        raise ValueError("Verify native saving preferences on this COMSOL build before delivery")
    if optimize == "size":
        optimize = "filesize"
    action, name = ("design-copy", "design.mph") if design_only else ("model-copy", "copy.mph")
    work, _ = _run_model(scope, bin_dir, version, source_name="ModelRun", input_model=model,
                         settings=dict(operation=action, optimize=optimize), space_bytes=space_bytes,
                         readback=lambda directory: (directory/name).stat().st_size)
    return work/name


def export_model(work, target):
    """Independent desktop copy of saved geometry or solution. No claim of rebuildability."""
    work, target = Path(work).resolve(), Path(target).resolve()
    if work in target.parents or target.suffix.lower() != ".mph":
        raise ValueError("Specify a new MPH path distinct from the original")
    models = {n for _, names in _RESULTS.values() for n in names if n.endswith(".mph") and (work/n).is_file()}
    if len(models) != 1:
        raise ValueError("Expected one native model artifact")
    return desktop_copy(work/models.pop(), target)


def _result_files(source, operation, input_model):
    spec = _RESULTS.get((source, operation))
    if spec is None or (input_model is not None) != _loads_model(operation):
        raise ValueError("COMSOL entry, action and model mismatch")
    return spec


def _growth(kind, settings, model_bytes, output_bytes, class_bytes):
    """Loading a shared model still needs read scratch, but no private input copy."""
    frames = len(str(settings.get("particle_times", settings.get("times", ""))).split()) or 1
    probes = str(settings["probes"]).count(";")+1 if settings.get("probes") else 0
    births = str(settings["birth"]).count(";")+1 if settings.get("birth") else 0
    # Text width, additional events and Java metadata are estimates even for fixed sample counts.
    tables = max(output_bytes, 32*frames*(10*probes + 16*births))
    parts = [Growth("Input MPH", 0 if "input_path" in settings else model_bytes, retained=0),
             Growth("Java class", class_bytes, retained=0),
             Growth("Private configuration and preferences", 9 << 20, "estimated", retained=0),
             Growth("Settings, logs and tables", tables + (1 << 20) +
                    sum(len(k)+len(str(v))+3 for k, v in settings.items()), "estimated")]
    if model_bytes:
        parts.append(Growth("Model read scratch", model_bytes, "estimated", final=0))
    if kind != "read":
        parts.append(Growth("Saved model", None, "unknown"))
        if kind == "solve":
            parts.append(Growth("Solver scratch", None, "unknown", final=0))
    return tuple(parts)


def _model_request(inputs, bin_dir, bytecode, version, *, settings, input_model, space_bytes,
                   readback=None, parameters=None, output_bytes=0, bound=None, cores=None):
    bound = bound or BoundFiles(inputs.identify)
    stamp = bound.identify(input_model) if input_model is not None else None
    # A previous operation's location is never an instruction for the next one.
    settings = {k: v for k, v in settings.items() if k not in ("input_path", "input_identity")}
    if isinstance(parameters, dict):
        parameters = {k: v for k, v in parameters.items() if k not in ("input_path", "input_identity")}
    bytecode = Path(bytecode).resolve(strict=True)
    source, operation = bytecode.stem, settings["operation"]
    kind, names = _result_files(source, operation, input_model)
    if parameters is None:
        parameters = settings
    cores = _CORES if cores is None else cores
    if kind == "solve":
        parameters = (parameters, {"-np": cores})
    key = batch_key(bin_dir, bytecode, version, operation, parameters, input_identity=stamp,
                    identify=bound.identify)
    model_bytes = 0 if input_model is None else bound.watch(input_model)[2]
    # Do not transfer solver estimates across meshes, input models or solver settings.
    class_id = bound.identify(bytecode)
    scale = hashlib.sha256(json.dumps((version, cores, stamp, class_id, settings),
                                      sort_keys=True, allow_nan=False).encode()).hexdigest()

    # Only published, self-contained native products. An external file digest alone
    # does not protect a model from a concurrent writer or changing neighbours.
    if stamp and (origin := inputs.production(input_model, stamp)):
        path = Path(input_model).resolve(strict=True)
        if path.name == "design.mph" and operation != "design-copy":
            raise ValueError("A design-only delivery cannot supply computed data")
        spec = path.with_name("input.properties")
        producers = [op for (_, op), (_, outputs) in _RESULTS.items() if path.name in outputs]
        if (version == "6.4.0.293" and producers and path.as_posix().isascii() and spec.is_file()
                and inputs.production(spec, bound.identify(spec)) == origin
                and bound.watch(path.with_suffix(".mph.lock")) is None):
            producer = _settings(path.parent, *producers)
            if (not any(k.endswith(".file") for k in producer)
                    and (not producer["operation"].endswith("-copy") or "input_path" in producer)):
                settings = dict(settings, input_path=path.as_posix())
    expected = {k: str(v) for k, v in settings.items()}
    if stamp is not None:
        expected["input_identity"] = stamp

    def check_settings(work):
        if _settings(work, operation) != expected:
            raise ValueError("COMSOL settings changed before publication")

    def prepare(work):
        bound.check()
        batch = _batch(bin_dir, bytecode, work, settings=settings, input_model=input_model,
                       input_identity=stamp, class_id=class_id, inputs=inputs, names=names, cores=cores)
        check_settings(work)
        return batch.argv

    def collect(work):
        check_settings(work)
        if kind == "solve":
            _solver_settings(work/"batch.log", cores, settings.get("particle_only") == "on",
                             len(settings.get("left_sweep_v", "").split()))
        if readback:
            readback(work)
        settings_file = "input.properties"
        role = "design" if operation == "design-copy" else "model"
        outputs = [(role, None, (settings_file, n)) for n in names if n.endswith(".mph")]
        tables = tuple(n for n in names if not n.endswith(".mph"))
        if tables:
            outputs.append(("readback", None, (settings_file, *tables)))
        if source == "DriveRun":
            outputs.append(("field", None, (settings_file, *names)))
            if operation.startswith(("drive-", "electrode-")):
                outputs.append(("motion", None, (settings_file, *names)))
        copies = (bytecode.name, "input.mph") if stamp and "input_path" not in settings else (bytecode.name,)
        products = (settings_file, "process.log", "batch.log", *names)
        # Keep the vendor status with the logs, separate from the scientific outputs.
        status = work/f"{bytecode.name}.status"
        if status.is_file():
            products += (status.name,)
        return Files(products, copies, outputs)

    # Earlier model consumers did not bind the staged MPH to its producer.
    revision = "v3" if input_model is not None else "v2"
    return Operation(method=f"comsol.{source}.{operation}.{revision}", kind=kind, key=key, prepare=prepare,
                     observe=partial(_observe, operation=operation), collect=collect,
                     growth=_growth(kind, settings, model_bytes, output_bytes, bound.watch(bytecode)[2]),
                     scale=scale, allowance=space_bytes,
                     read_only=(Path(settings["input_path"]),) if "input_path" in settings else (),
                     cores=cores, exclusive=EXCLUSIVE_PROCESSES,
                     check_inputs=bound.check, inputs=bound.identities)


def _solver_settings(path, cores, particle_only, sweep_points=0):
    """Verify native reports, counting solver phases separately from metered invocations."""
    phases = []
    reported = set()
    points = 0
    with path.open("rb") as stream:
        for line in stream:
            count = re.search(rb"Using \d+ sockets? with (\d+) cores? in total", line)
            if count:
                reported.add(int(count[1]))
            if sweep_points and line.startswith(b"Continuation parameter leftVoltage ="):
                points += 1
            if particle_only and line.startswith(b"<---- ") and b" Solver " in line:
                phases.append(line)
    if reported != {cores}:
        raise ValueError("Missing or inconsistent COMSOL core count")
    if points != sweep_points:
        raise ValueError("Missing or extra COMSOL continuation steps")
    if particle_only and (len(phases) != 1 or not phases[0].startswith(
            b"<---- Time-Dependent Solver 1 in Trace only in stored electrode")):
        raise ValueError("Stored field requires exactly one particle solver")


def _run_model(scope: Submission, bin_dir, version, *, settings, readback, input_model, space_bytes,
               source_name, parameters=None, output_bytes=0, bound=None):
    """Check one result on first publication or read it once from the selected generation."""
    checked = None

    def validate(work):
        nonlocal checked
        checked = readback(work)

    kind, _ = _result_files(source_name, settings["operation"], input_model)
    if type(scope) is not Submission or scope.kind != kind:
        raise PermissionError("COMSOL action outside submission scope")
    bound = bound or BoundFiles(scope.inputs.identify)
    if input_model is not None:
        bound.identify(input_model)
    bytecode = compiled_class(scope, bin_dir, version, source_name)
    op = _model_request(scope.inputs, bin_dir, bytecode, version, settings=settings,
                        parameters=parameters, readback=validate, input_model=input_model,
                        bound=bound, space_bytes=space_bytes, output_bytes=output_bytes, cores=scope.cores)
    work = scope.send(op)
    if checked is None and kind == "solve" and not op.observe(work, 0).complete:
        raise ValueError("Stored COMSOL solver log does not confirm a clean solve")
    return work, checked if checked is not None else readback(work)


def _batch(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    settings: dict[str, str | int | float],
    input_model: Path | str | None,
    input_identity: str | None = None,
    class_id: str | None = None,
    inputs=None,
    names=None,
    cores=_CORES,
) -> Batch:
    executable = (Path(bin_dir) / "comsolbatch.exe").resolve(strict=True)
    bytecode = Path(bytecode).resolve(strict=True)
    if names is None:
        _, names = _result_files(bytecode.stem, settings["operation"], input_model)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise FileExistsError(f"Expected empty COMSOL workspace {work}")
    if input_model is not None:
        if inputs is None:
            raise ValueError("Reopening requires working-copy access")
        if "input_path" not in settings:
            inputs.stage_copy(input_model, work/"input.mph", expected=input_identity)
        elif settings["input_path"] != Path(input_model).resolve(strict=True).as_posix():
            raise ValueError("Input path differs from protected model")
        if input_identity is not None:
            settings = {**settings, "input_identity": input_identity}
    # COMSOL writes .status beside -inputfile, including on read-only runs.
    local_class = work/bytecode.name
    if inputs is None:
        desktop_copy(bytecode, local_class)
    else:
        inputs.stage_copy(bytecode, local_class, expected=class_id)
    write_settings(work, settings)
    # Only the trusted local model class needs file access. Leave application preferences intact.
    preferences = work / "preferences"
    preferences.mkdir()
    prefs = "security.external.filepermission=full\n"
    if bytecode.stem == "ModelRun":
        # COMSOL batch's method context does not support ModelUtil.setPreference.
        if settings["optimize"] not in ("speed", "filesize"):
            raise ValueError("Unknown native saving preference")
        prefs += f"save.saving.optimize={settings['optimize']}\n"
    (preferences / "comsol.prefs").write_text(prefs, encoding="ascii")
    log = work / "batch.log"
    argv = (
        str(executable), "-np", str(cores), "-autosave", "off", "-tmpdir", str(work),
        "-configuration", str(work/"configuration"), "-data", str(work/"data"),
        "-recoverydir", str(work/"recovery"),
        "-prefsdir", str(preferences), "-migrateprefs", "off", "-inputfile", str(local_class),
        # Each one-shot Java process saves only the requested model and owns its lifetime.
        "-nosave",
        "-batchlog", str(log),
    )
    model = next((work/name for name in names if name.endswith(".mph")), None)
    return Batch(argv, work, work/names[0], log, model)
