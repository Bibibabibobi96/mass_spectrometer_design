"""SIMION 原生文件的路径、数值和 Lua 编码。"""

import json
from importlib.resources import files
from math import isfinite
from pathlib import Path

import numpy as np

_GEOMETRY_ONLY_PREFIX = "; MSDesign geometry only: "
_BATCH_ARGS = ("--quiet", "--nogui", "--noprompt")


def birth_binding(source):
    """Bind the one-based SIMION ordinals to the supplied ordered release, outside Lua arithmetic."""
    return "-- msdesign ordered births sha256 " + source.birth_digest


def _number(value):
    value = float(value)
    if not isfinite(value):
        raise ValueError("SIMION 输入须有限")
    return format(value, ".17g")


def _wire(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, Path)):
        return json.dumps(str(value), ensure_ascii=False)
    if isinstance(value, dict):
        return "{" + ",".join(f"[{_wire(k)}]={_wire(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (tuple, list, np.ndarray)):
        return "{" + ",".join(map(_wire, value)) + "}"
    return _number(value)


def _absolute(path):
    path = Path(path).resolve()
    if not path.as_posix().isascii():
        raise ValueError("SIMION 原生文件使用绝对 ASCII 路径")
    return path


def _write(path, text):
    with path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(text)


def _resource(work, filename, output=None):
    text = files(__package__).joinpath(filename).read_text(encoding="ascii")
    _write(work / (output or filename), text)
