"""COMSOL Java 编译、批处理准备和原生摘要读取。"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from functools import partial
from importlib.resources import files
from pathlib import Path

from ...invocations.operation import Evidence, Files, Operation, Submission
from ..desktop import BoundFiles, EXCLUSIVE_PROCESSES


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
        raise ValueError("未知 COMSOL Java 入口")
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
                raise ValueError("COMSOL 编译未产生可用类")
        return Files((java, bytecode))

    return Operation(method=f"comsol.compile.{source_name}.v1", kind="compile", key=signature.hexdigest(),
                     prepare=prepare, observe=partial(_observe, operation="compile"),
                     collect=collect, exclusive=EXCLUSIVE_PROCESSES, check_inputs=bound.check)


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
        raise ValueError("COMSOL 操作与请求不符")
    return settings


def _loads_model(operation):
    return operation not in ("geometry-build", "plate-solve", "drive-solve", "compile")


def _observe(work, code, *, operation):
    """Only stdout counts starts. batch.log echoes some of the same messages."""
    log = work/"process.log"
    lines = log.read_bytes().splitlines() if log.is_file() else []
    start, end = b"MSDESIGN_COMSOL_SOLVE_START", b"MSDESIGN_COMSOL_COMPLETE"
    count = lines.count(start)
    solve = operation.endswith("-solve")
    load = b"MSDESIGN_COMSOL_LOAD_NS="
    events = [line for line in lines if line in (start, end) or line.startswith(load)]
    if operation == "compile" and not count:
        return Evidence(code == 0 and not events)
    loaded = _loads_model(operation)
    complete = (not loaded or bool(events) and events[0].removeprefix(load).isdigit())
    complete &= events[int(loaded):] == ([start, end] if solve else [end])
    if count or solve:
        return Evidence(complete, "solve", count or None)
    return Evidence(complete)


# One source of truth for the Java entry, metered action and required result files.
# The first file is Batch.result. TerminalRun and ParticleRun give different particle reads.
_RESULTS = {
    ("DriveRun", "electrode-solve"): ("solve", ("drive.json", "drive.mph")),
    ("DriveRun", "electrode-read"): ("read", ("drive.json",)),
    ("DriveRun", "drive-solve"): ("solve", ("drive.json", "drive.mph")),
    ("DriveRun", "drive-read"): ("read", ("drive.json",)),
    ("PlateRun", "plate-solve"): ("solve", ("plate.csv", "plate-info.csv", "plate.mph")),
    ("PlateRun", "plate-read"): ("read", ("plate.csv", "plate-info.csv")),
    ("ParticleRun", "particle-read"): ("read", ("particles.csv", "particles-info.csv")),
    ("GeometryRun", "geometry-build"): ("prepare", ("geometry.json", "geometry.mph")),
    ("GeometryRun", "geometry-read"): ("read", ("geometry.json",)),
    ("TerminalRun", "particle-solve"): ("solve", ("particles.mph",)),
    ("TerminalRun", "particle-read"): ("read", ("terminal.json",)),
}


def _result_files(source, operation, input_model):
    spec = _RESULTS.get((source, operation))
    if spec is None or (input_model is not None) != _loads_model(operation):
        raise ValueError("COMSOL 入口、动作与输入模型不符")
    return spec


def _model_request(inputs, bin_dir, bytecode, version, *, operation, parameters, build,
                   input_model, space_bytes, readback=None, output_bytes=0, bound=None):
    bound = bound or BoundFiles(inputs.identify)
    stamp = bound.identify(input_model) if input_model is not None else None
    source = Path(bytecode).stem
    kind, names = _result_files(source, operation, input_model)
    key = batch_key(bin_dir, bytecode, version, operation, parameters, input_identity=stamp,
                    identify=bound.identify)
    if input_model is not None:
        space_bytes = max(space_bytes or 0, Path(input_model).stat().st_size + output_bytes)

    def prepare(work):
        bound.check()
        batch = build(bin_dir, bytecode, work, input_model=input_model, input_identity=stamp,
                      inputs=inputs)
        _settings(work, operation)
        return batch.argv

    def collect(work):
        _settings(work, operation)
        if readback:
            readback(work)
        return Files(("input.properties", "process.log", "batch.log", *names), ("input.mph",) if stamp else ())

    # Earlier model consumers did not bind the staged MPH to its producer.
    revision = "v3" if input_model is not None else "v2"
    return Operation(method=f"comsol.{source}.{operation}.{revision}", kind=kind, key=key, prepare=prepare,
                     observe=partial(_observe, operation=operation), collect=collect,
                     peak_bytes=space_bytes or 0, exclusive=EXCLUSIVE_PROCESSES, check_inputs=bound.check)


def _run_model(scope: Submission, bin_dir, version, *, operation, parameters, build, readback,
               input_model, space_bytes, source_name, output_bytes=0, bound=None):
    """Check one result on first publication or read it once from the selected generation."""
    checked = None

    def validate(work):
        nonlocal checked
        checked = readback(work)

    kind, _ = _result_files(source_name, operation, input_model)
    if type(scope) is not Submission or scope.kind != kind:
        raise PermissionError("COMSOL 动作超出本次提交范围")
    bound = bound or BoundFiles(scope.inputs.identify)
    if input_model is not None:
        bound.identify(input_model)
    bytecode = compiled_class(scope, bin_dir, version, source_name)
    op = _model_request(scope.inputs, bin_dir, bytecode, version, operation=operation,
                        parameters=parameters, build=build, readback=validate, input_model=input_model,
                        bound=bound, space_bytes=space_bytes, output_bytes=output_bytes)
    work = scope.send(op)
    return work, checked if checked is not None else readback(work)


def _batch(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    settings: dict[str, str | int | float],
    input_model: Path | str | None,
    input_identity: str | None = None,
    inputs=None,
) -> Batch:
    executable = (Path(bin_dir) / "comsolbatch.exe").resolve(strict=True)
    bytecode = Path(bytecode).resolve(strict=True)
    _, names = _result_files(bytecode.stem, settings["operation"], input_model)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise FileExistsError(f"COMSOL 工作目录须为空：{work}")
    if input_model is not None:
        if inputs is None:
            raise ValueError("重开模型需要工作副本能力")
        inputs.stage_copy(input_model, work/"input.mph", expected=input_identity)
        if input_identity is not None:
            settings = {**settings, "input_identity": input_identity}
    (work / "input.properties").write_text(
        "".join(f"{key}={value}\n" for key, value in settings.items()),
        encoding="ascii",
    )
    # 仅本进程的可信模型类需要文件访问权。应用程序和用户设置留在原位置。
    preferences = work / "preferences"
    preferences.mkdir()
    (preferences / "comsol.prefs").write_text("security.external.filepermission=full\n", encoding="ascii")
    log = work / "batch.log"
    argv = (
        str(executable), "-np", "2", "-autosave", "off", "-tmpdir", str(work),
        "-prefsdir", str(preferences), "-migrateprefs", "off", "-inputfile", str(bytecode),
        # Each one-shot Java process saves only the requested model and owns its lifetime.
        "-nosave",
        "-batchlog", str(log),
    )
    model = next((work/name for name in names if name.endswith(".mph")), None)
    return Batch(argv, work, work/names[0], log, model)


def _info(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1:
        raise ValueError(f"原生结果摘要须恰有一行：{path}")
    return rows[0]
