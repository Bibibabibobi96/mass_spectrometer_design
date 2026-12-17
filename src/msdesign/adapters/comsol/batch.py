"""COMSOL Java 编译、批处理准备和原生摘要读取。"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from ...store.assets import fingerprint, identity


@dataclass(frozen=True)
class Batch:
    argv: tuple[str, ...]
    cwd: Path
    result: Path
    log: Path
    model: Path | None


def compile_command(
    bin_dir: Path | str, cache_root: Path | str, *, version: str,
    source_name: str = "ModelRun",
) -> tuple[Path, tuple[str, ...] | None]:
    """按源、安装版本和编译器复用；没有缓存时返回 COMSOL 编译命令。"""
    compiler = (Path(bin_dir) / "comsolcompile.exe").resolve(strict=True)
    if source_name not in {"ModelRun", "GeometryRun", "TerminalRun"}:
        raise ValueError("未知 COMSOL Java 入口。")
    source = files(__package__).joinpath(f"{source_name}.java").read_bytes()
    signature = hashlib.sha256(source)
    signature.update(f"{version}\n{compiler}\n{fingerprint(compiler)}".encode())
    directory = Path(cache_root).resolve() / signature.hexdigest()[:20]
    directory.mkdir(parents=True, exist_ok=True)
    java = directory / f"{source_name}.java"
    bytecode = directory / f"{source_name}.class"
    if java.exists() and java.read_bytes() != source:
        raise ValueError(f"编译缓存源码已改变：{java}")
    if not java.exists():
        java.write_bytes(source)
    if bytecode.is_file() and bytecode.stat().st_size:
        return bytecode, None
    return bytecode, (str(compiler), str(java))


def compiled_class(run, bin_dir, cache, version, source_name="ModelRun"):
    """在同一执行索引下复用本机版本的 Java 类。"""
    bytecode,command = compile_command(bin_dir,cache,version=version,source_name=source_name)
    if command:
        def verify(_):
            if not bytecode.is_file() or bytecode.stat().st_size==0:
                raise ValueError("COMSOL 编译未产生可用类")
        run.native("compile",bytecode.parent.name,lambda _:command,validate=verify)
        if not bytecode.exists():
            raise FileNotFoundError(bytecode)
    return bytecode


def batch_key(bin_dir, bytecode, version, operation, parameters, *, input_identity=None):
    executable = (Path(bin_dir) / "comsolbatch.exe").resolve(strict=True)
    parts = (operation, version, fingerprint(bytecode),
             (str(executable), fingerprint(executable)),
             parameters, input_identity)
    return hashlib.sha256(json.dumps(parts,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _run_model(run, bin_dir, cache, version, *, kind, operation, parameters, build, readback,
               input_model, space_bytes, source_name="ModelRun", output_bytes=0):
    """Run one Java operation. Check the same native output on new and reused attempts."""
    stamp = run.fingerprint(input_model) if input_model is not None else None
    bytecode = compiled_class(run, bin_dir, cache, version, source_name)
    key = batch_key(bin_dir, bytecode, version, operation, parameters, input_identity=stamp)

    def prepare(work):
        return build(bin_dir, bytecode, work, input_model=input_model, input_identity=stamp,
                     fingerprint_model=run.fingerprint if input_model is not None else None).argv

    if input_model is not None:
        space_bytes = max(space_bytes or 0, Path(input_model).stat().st_size + output_bytes)
    checked = None

    def validate(work):
        nonlocal checked
        checked = readback(work)

    work = run.native(kind, key, prepare, validate=validate, space={run.root: space_bytes})
    return work, checked if checked is not None else readback(work)


def _batch(
    bin_dir: Path | str,
    bytecode: Path | str,
    work: Path | str,
    *,
    settings: dict[str, str | int | float],
    result: str,
    input_model: Path | str | None,
    input_identity: str | None = None,
    fingerprint_model=None,
) -> Batch:
    executable = (Path(bin_dir) / "comsolbatch.exe").resolve(strict=True)
    bytecode = Path(bytecode).resolve(strict=True)
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise FileExistsError(f"COMSOL 工作目录须为空：{work}")
    if input_model is not None:
        source = Path(input_model).resolve(strict=True)
        before = identity(source)
        if input_identity is None or input_identity.startswith("managed:"):
            if input_identity is not None and (
                fingerprint_model is None or fingerprint_model(source) != input_identity
            ):
                raise ValueError("COMSOL managed model differs from the requested model.")
            shutil.copyfile(source, work / "input.mph")
        else:
            digest = hashlib.sha256()
            with source.open("rb") as incoming, (work / "input.mph").open("xb") as staged:
                while chunk := incoming.read(1024 * 1024):
                    digest.update(chunk)
                    staged.write(chunk)
            if digest.hexdigest() != input_identity:
                raise ValueError("COMSOL staged model differs from the requested model.")
        if identity(source) != before:
            raise ValueError("COMSOL source model changed while staging.")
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
        "-outputfile", str(work / "batch-output.mph"), "-batchlog", str(log),
    )
    model_name = {"plate-solve": "plate.mph", "geometry-build": "geometry.mph",
                  "particle-solve": "particles.mph"}.get(settings["operation"])
    model = work / model_name if model_name else None
    return Batch(argv, work, work / result, log, model)


def _info(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1:
        raise ValueError(f"原生结果摘要须恰有一行：{path}")
    return rows[0]
