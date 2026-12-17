"""各局部窗按输入优先级选取，最后一项须为父域。"""

import struct

import numpy as np

from ...physics.quantities import array64
from .inputs import _resource, _wire, _write

_HEADER = struct.Struct("<iidiiiiddd")


def response_settings_v(weights, *, settings_v=None):
    """Fast-adjust settings for a family of 10 kV-normalized full responses."""
    weights = array64(weights)
    if weights.ndim != 1 or len(weights) < 2:
        raise ValueError("响应族须有基线和端点")
    mapped = array64(10000.*weights)
    if settings_v is not None:
        supplied = array64(settings_v)
        if supplied.shape != mapped.shape or not np.allclose(mapped, supplied, rtol=0, atol=1e-8):
            raise ValueError("native response settings disagree with electrode voltages")
    return tuple(map(float, mapped))


def _region_header(path, size_xyz, pitch_mm):
    with path.open("rb") as stream:
        raw = stream.read(_HEADER.size)
    if len(raw) != _HEADER.size:
        raise ValueError(f"区域 PA 头不完整 {path}")
    mode, symmetry, maximum, nx, ny, nz, flags, *pitch = _HEADER.unpack(raw)
    if (mode != -2 or min(nx, ny, nz) < 1 or not np.isfinite(pitch).all() or min(pitch) <= 0
            or (size_xyz is not None and (nx, ny, nz) != tuple(size_xyz))
            or (pitch_mm is not None and (len(pitch_mm) != 3 or not np.allclose(pitch, pitch_mm, rtol=0, atol=1e-12)))):
        raise ValueError(f"区域 PA 网格与设定不符 {path}")
    return (nz, ny, nx), np.asarray(pitch)*.001, symmetry, flags, maximum


def potential_nodes(path, indices_zyx, *, size_xyz=None, pitch_mm=None):
    """Read only the requested vacuum nodes of an x-symmetric electrostatic scalar PA."""
    shape, pitch_m, symmetry, flags, maximum = _region_header(path, size_xyz, pitch_mm)
    if symmetry != 1 or flags & 7 != 1 or not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("需要三维 x 对称标量 PA")
    indices = tuple(map(np.asarray, indices_zyx))
    for idx, n in zip(indices, shape, strict=True):
        if idx.dtype.kind not in "iu" or not idx.size or np.any(idx < 0) or np.any(idx >= n):
            raise ValueError("子域索引无效或越界")
    values = np.memmap(path, mode="r", dtype="<f8", offset=_HEADER.size, shape=shape)[indices]
    if not np.isfinite(values).all() or np.max(abs(values)) > maximum:
        raise ValueError("子域含电极或缺失值")
    return values, pitch_m


def potential_block(path, center_zyx, radius):
    """只读 SIMION -2 三维 x 对称 PA，返回等距真空子域。"""
    indices = [np.arange(c-radius,c+radius+1) for c in center_zyx]
    indices[2] = abs(indices[2])
    block, pitch = potential_nodes(path, np.ix_(*indices))
    if not pitch[0] == pitch[1] == pitch[2]:
        raise ValueError("需要等距标量 PA")
    return block, pitch[0]


def stage_regions(work, regions, variables):
    if not regions or "box" in regions[-1]:
        raise ValueError("缺少父域")
    validate_region_grids(regions)
    _resource(work, "regional.lua")
    layout, settings = [], []
    for i, region in enumerate(regions, 1):
        row = dict(region)
        volts = row.pop("volts", ())
        if len(volts):
            keys = [f"region{i}_response{j}_v" for j in range(1, len(volts)+1)]
            variables.update(zip(keys, volts, strict=True))
            settings.append(f"    regions[{i}].volts = {{" + ",".join(keys) + "}")
        layout.append(row)
    _write(work/"regions.lua", "return "+_wire(layout)+"\n")
    return "\n".join(settings)


def validate_region_grids(regions):
    """Check declared PA node counts and unscaled millimeter pitch before launching Fly."""
    for region in regions:
        paths = [region["path"]]
        if "volts" in region:
            paths.append(region["boundary"])
            paths.extend(region["path"].with_suffix(f".pa{i}") for i in range(1,len(region["volts"])+1))
        for path in paths:
            _region_header(path, region["size"], region["pitch"])


def region_files(directory, grid, *, boundary_dir=None, voltages=None):
    """Map numbered scalar PAs or an adjustable family, windows before background."""
    result = []
    for i in (*range(1, len(grid)), 0):
        origin, pitch, size, box = grid[i]
        region = dict(origin=origin, pitch=pitch, size=size)
        if box:
            region["box"] = box
        if boundary_dir is not None:
            name = f"window_{i-1}" if i else "parent"
            region.update(path=directory/(name+".pa0"), volts=voltages,
                          boundary=boundary_dir/f"{i}.pa")
        else:
            region["path"] = directory/f"{i}.pa"
        result.append(region)
    return result
