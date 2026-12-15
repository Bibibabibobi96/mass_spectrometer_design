"""各局部窗按输入优先级选取，最后一项须为父域。"""
from . import _resource, _write, _wire


def potential_block(path, center_zyx, radius):
    """只读 SIMION -2 三维 x 对称 PA，返回等距真空子域。"""
    import struct
    import numpy as np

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
    for r in regions:
        if not r["path"].is_file():
            raise FileNotFoundError(r["path"])
        if "volts" in r and not r["boundary"].is_file():
            raise FileNotFoundError(r["boundary"])
    _resource(work, "regional.lua")
    _write(work/"regions.lua","return "+_wire(regions)+"\n")
