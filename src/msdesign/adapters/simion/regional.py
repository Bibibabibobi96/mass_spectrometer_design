"""各局部窗按输入优先级选取，最后一项须为父域。"""

import numpy as np

from ...physics.quantities import array64
from .inputs import _resource, _wire, _write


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


def potential_block(path, center_zyx, radius):
    """只读 SIMION -2 三维 x 对称 PA，返回等距真空子域。"""
    import struct

    with path.open("rb") as stream:
        mode, symmetry, maximum, nx, ny, nz, flags, dx, dy, dz = struct.unpack(
            "<iidiiiiddd", stream.read(56))
    if mode != -2 or symmetry != 1 or flags & 7 != 1 or not dx == dy == dz:
        raise ValueError("需要三维 x 对称等距标量 PA")
    values = np.memmap(path,mode="r",dtype="<f8",offset=56,shape=(nz,ny,nx))
    indices = [np.arange(c-radius,c+radius+1) for c in center_zyx]
    indices[2] = abs(indices[2])
    if min(indices[0][0],indices[1][0])<0:
        raise ValueError("子域越界")
    block = values[np.ix_(*indices)]
    if not np.isfinite(block).all() or np.max(abs(block)) > maximum:
        raise ValueError("子域含电极或缺失值")
    return block,dx*.001

def stage_regions(work, regions):
    if not regions or "box" in regions[-1]:
        raise ValueError("缺少父域")
    validate_region_grids(regions)
    _resource(work, "regional.lua")
    _write(work/"regions.lua","return "+_wire(regions)+"\n")


def validate_region_grids(regions):
    """Check declared PA node counts and unscaled millimeter pitch before launching Fly."""
    import math
    import struct

    header = struct.Struct("<iidiiiiddd")
    for region in regions:
        paths = [region["path"]]
        if "volts" in region:
            paths.append(region["boundary"])
            paths.extend(region["path"].with_suffix(f".pa{i}") for i in range(1,len(region["volts"])+1))
        for path in paths:
            with path.open("rb") as stream:
                raw = stream.read(header.size)
            if len(raw) != header.size:
                raise ValueError(f"区域 PA 头不完整 {path}")
            mode, _, _, nx, ny, nz, _, dx, dy, dz = header.unpack(raw)
            if (mode != -2 or (nx, ny, nz) != tuple(region["size"])
                    or not all(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
                               for actual, expected in zip((dx, dy, dz), region["pitch"], strict=True))):
                raise ValueError(f"区域 PA 网格与设定不符 {path}")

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
