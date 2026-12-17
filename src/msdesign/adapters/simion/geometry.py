"""SIMION's analytic GEM primitives in a positive Cartesian grid."""

from math import ceil

from ...geometry.electrodes import members
from ...geometry.solids import Cylinder
from ...physics.quantities import real64, vector


def group_numbers(bodies):
    keys = dict.fromkeys((instance, body.group) for instance, body, *_ in bodies)
    if not 1 <= len(keys) <= 127:
        raise ValueError("SIMION 实体电极须对应 1 至 127 个电势组")
    return {key: i for i, key in enumerate(keys, 1)}


def _grid(extent_m, pitch_m):
    pitch = real64(pitch_m)
    if pitch <= 0 or min(extent_m) <= 0:
        raise ValueError("格距和计算区域须为正")
    shape = ",".join(str(ceil(length / pitch) + 1) for length in extent_m)
    return f"pa_define({shape},planar,none,electrostatic,,{pitch*1000},surface=none)"


def cylinder_gem(geometry, *, pitch_m, extent_m):
    """One solid circular rod per body. Never silently omit a bore or cut."""
    extent = vector(extent_m, 3)
    lines = [_grid(extent, pitch_m)]
    bodies = members(geometry)
    groups = group_numbers(bodies)
    for instance, electrode in bodies:
        body = electrode.body
        if type(body.shape) is not Cylinder:
            raise ValueError(f"{instance}/{body.name} 不是实心圆杆")
        low, high = body.bounds_m
        if min(low) < 0 or any(a > b for a, b in zip(high, extent, strict=True)):
            raise ValueError(f"圆杆 {instance}/{body.name} 超出计算区域")
        endpoints = body.placement.position([[0, 0, 0], [0, 0, body.shape.length_m]])
        args = ",".join(f"{value*1000:.12g}" for value in (*endpoints.flat, body.shape.radius_m))
        group = groups[instance, electrode.group]
        lines.append(f"e({group}) {{ fill {{ within {{ cylinder3d({args}) }} }} }}")
    return "\n".join(lines)+"\n", groups


def plate_gem(*, pitch_m, width_m, gap_m, backing_m):
    """Plate fixture with a zero-thickness lower boundary and a solid upper backing."""
    width, gap, backing = vector((width_m, gap_m, backing_m), 3)
    if min(width, gap, backing) <= 0:
        raise ValueError("平板尺寸须为正")
    header = _grid((width, width, gap + backing), pitch_m)
    w, z, end = width * 1000, gap * 1000, (gap+backing)*1000
    return (header + "\n"
            f"e(1) {{ fill {{ within {{ box3d(0,0,0,{w:.12g},{w:.12g},0) }} }} }}\n"
            f"e(2) {{ fill {{ within {{ box3d(0,0,{z:.12g},{w:.12g},{w:.12g},{end:.12g}) }} }} }}\n")
