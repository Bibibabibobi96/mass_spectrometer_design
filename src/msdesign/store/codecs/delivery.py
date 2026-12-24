"""Explicit, portable file sets. No directory discovery and no general-purpose archive extraction."""
from hashlib import file_digest, sha256
import json
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .parameters import parse_parameters


def fingerprint(path):
    with Path(path).open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        return size, file_digest(stream, "sha256").hexdigest()


def _member(name):
    parts = name.split("/")
    if any(not p or p in (".", "..") or p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
           or any(c in '<>:"\\|?*' or ord(c) < 32 for c in p) for p in parts):
        raise ValueError("Unsafe delivery member")
    return "files/" + name


def _copy(source, target, size, digest):
    h = sha256()
    remaining = size
    while block := source.read(1024*1024):
        remaining -= len(block)
        if remaining < 0:
            raise ValueError("Unexpected delivery size")
        h.update(block)
        target.write(block)
    if remaining or h.hexdigest() != digest:
        raise ValueError("Delivery resource mismatch")


def archive_bytes(record, files):
    """ZIP_STORED with no comments, same-volume rename, including room for ZIP64 headers."""
    data = len(json.dumps(record, allow_nan=False, indent=2).encode()) + sum(size for _, size, _ in files.values())
    return data + 512 + sum(192+2*len(_member(n).encode()) for n in files)


def write_archive(path, record, files):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "delivery.zip"
        with ZipFile(staged, "x") as archive:
            archive.writestr("model.msd.json", json.dumps(record, allow_nan=False, indent=2))
            for name, (source, size, digest) in files.items():
                with Path(source).open("rb") as src, archive.open(_member(name), "w", force_zip64=True) as dst:
                    _copy(src, dst, size, digest)
        staged.rename(path)


def read_archive(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(k.casefold() for k in names)) != len(names) or "model.msd.json" not in names:
            raise ValueError("Duplicate archive entry or missing model")
        return parse_parameters(archive.read("model.msd.json")), tuple(k for k in names if k != "model.msd.json")


def unpack_files(path, target, files):
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "files"
        staged.mkdir()
        with ZipFile(path) as archive:
            for name, (size, digest) in files.items():
                entry = archive.getinfo(_member(name))
                if entry.file_size != size:
                    raise ValueError("Unexpected delivery size")
                dest = staged / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, dest.open("xb") as dst:
                    _copy(src, dst, size, digest)
        staged.rename(target)
