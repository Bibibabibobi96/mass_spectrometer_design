"""SIMION paths, numeric values and Lua encoding."""

import json
import struct
from importlib.resources import files
from math import isfinite
from pathlib import Path

import numpy as np

from ...physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C

_GEOMETRY_ONLY_PREFIX = "; MSDesign geometry only: "
_BATCH_ARGS = ("--quiet", "--nogui", "--noprompt")
MOTION_FILES = ("config.lua", "run.fly2", "fly_started", "fly_completed", "terminal.json", "trajectory.jsonl")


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


def array_header(path, size_xyz, pitch_mm):
    with path.open("rb") as stream:
        symmetry, maximum, nx, ny, nz, flags, pitch = pa_header(stream)
        offset = stream.tell()
    if (min(nx, ny, nz) < 1 or not np.isfinite(pitch).all() or min(pitch) <= 0
            or (size_xyz is not None and (nx, ny, nz) != tuple(size_xyz))
            or (pitch_mm is not None and (len(pitch_mm) != 3 or not np.allclose(pitch, pitch_mm, rtol=0, atol=1e-12)))):
        raise ValueError(f"PA grid mismatch {path}")
    return (nz, ny, nx), np.asarray(pitch)*.001, symmetry, flags, maximum, offset


def potential_nodes(path, indices_zyx, *, mirror_x, size_xyz=None, pitch_mm=None):
    """Read only requested vacuum nodes. Require the exact intended mirror flags."""
    shape, pitch_m, symmetry, flags, maximum, offset = array_header(path, size_xyz, pitch_mm)
    if (type(mirror_x) is not bool or symmetry != 1 or flags & 7 != mirror_x
            or not np.isfinite(maximum) or maximum <= 0):
        raise ValueError("Expected 3D scalar PA with the declared mirror flags")
    indices = tuple(map(np.asarray, indices_zyx))
    for idx, n in zip(indices, shape, strict=True):
        if idx.dtype.kind not in "iu" or not idx.size or np.any(idx < 0) or np.any(idx >= n):
            raise ValueError("Invalid subdomain index or out of bounds")
    values = np.memmap(path, mode="r", dtype="<f8", offset=offset, shape=shape)[indices]
    if not np.isfinite(values).all() or np.max(abs(values)) > maximum:
        raise ValueError("Subdomain contains electrodes or missing values")
    return values, pitch_m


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


def write_births(path, source):
    """Write the native release in particle order with bounded auxiliary memory."""
    charge = _number(source.species.charge_c / ELEMENTARY_CHARGE_C)
    mass = _number(source.species.mass_kg / ATOMIC_MASS_KG)
    with path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write("particles {\n coordinates = 0,\n")
        for birth, position, velocity in zip(source.time_s, source.position_m, source.velocity_m_s, strict=True):
            pos = ",".join(map(_number, position * 1e3))
            vel = ",".join(map(_number, velocity * 1e-3))
            stream.write(f" standard_beam {{ n=1, tob={_number(birth * 1e6)}, mass={mass}, charge={charge},"
                         f" cwf=1, position=vector({pos}), velocity=vector({vel}) }},\n")
        stream.write("}\n")


def _resource(work, filename, output=None):
    text = files(__package__).joinpath(filename).read_text(encoding="ascii")
    _write(work / (output or filename), text)
