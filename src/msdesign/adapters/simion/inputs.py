"""SIMION paths, numeric values and Lua encoding."""

import json
import struct
from importlib.resources import files
from math import isfinite
from pathlib import Path

import numpy as np

_GEOMETRY_ONLY_PREFIX = "; MSDesign geometry only: "
_BATCH_ARGS = ("--quiet", "--nogui", "--noprompt")


def pa_header(stream):
    """Leave the cursor at the first node, including implicit 1 mm arrays."""
    raw = stream.read(32)
    if len(raw) != 32:
        raise ValueError("Incomplete PA header")
    mode, sym, maximum, nx, ny, nz, flags = struct.unpack("<iidiiii", raw)
    if mode == -1:
        pitch = (1.,)*3
    elif mode == -2 and len(extra := stream.read(24)) == 24:
        pitch = struct.unpack("<ddd", extra)
    else:
        raise ValueError("Unknown or incomplete PA header")
    return sym, maximum, nx, ny, nz, flags, pitch


def selected_window(windows, point_mm):
    """Same inclusive precedence as the native callback, before SI conversion."""
    for row in windows:
        b = row["active_mm"]
        if all(b[j] <= point_mm[j] <= b[j+3] for j in range(3)):
            return row
    return None


def birth_binding(source):
    """Bind the one-based SIMION ordinals to the supplied ordered release, outside Lua arithmetic."""
    return "-- msdesign ordered births sha256 " + source.birth_digest


def _number(value):
    value = float(value)
    if not isfinite(value):
        raise ValueError("SIMION inputs must be finite")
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
        raise ValueError("SIMION native files require absolute ASCII paths")
    return path


def _write(path, text):
    with path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(text)


def _resource(work, filename, output=None):
    text = files(__package__).joinpath(filename).read_text(encoding="ascii")
    _write(work / (output or filename), text)
