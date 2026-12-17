"""Rasterize placed electrodes on a Cartesian lattice, with optional drive bindings."""

from dataclasses import dataclass
from math import ceil, floor, prod
from operator import index

import numpy as np

from ...fields.drive import PulseDrive, StaticDrive
from ...geometry.electrodes import grid_members, members
from ...geometry.solids import bore, inside, local_xyz
from ...physics.quantities import real64, vector
from .geometry import StlProjection, group_numbers
from .inputs import _GEOMETRY_ONLY_PREFIX, _absolute, _number, _write


@dataclass(frozen=True)
class PulseResponse:
    start_s: float
    stop_s: float
    voltages_v: dict


@dataclass(frozen=True)
class GridProjection:
    gem: str
    origin_m: tuple
    pitch_m: tuple
    nodes: np.ndarray
    groups: dict
    node_counts: dict
    open_bores: dict
    baseline_v: dict
    pulses: tuple
    grid_counts: dict
    ideal_groups: tuple
    unsupported_groups: tuple

    def require_field_support(self):
        """Reject field or flight preparation when active electrical groups are absent."""
        if not self.baseline_v:
            raise ValueError("geometry-only projection has no drive bindings")
        if self.unsupported_groups:
            missing = ", ".join(f"{instance}/{group}" for instance, group in self.unsupported_groups)
            raise ValueError(f"SIMION has no electrical boundary for: {missing}")

    def voltages_at(self, experiment_time_s):
        """Return electrode volts on the half-open absolute pulse intervals."""
        if not np.isfinite(experiment_time_s):
            raise ValueError("experiment time must be finite")
        voltages = self.baseline_v.copy()
        for pulse in self.pulses:
            if pulse.start_s <= experiment_time_s < pulse.stop_s:
                for group, delta in pulse.voltages_v.items():
                    voltages[group] += delta
        return voltages


def _node_gem(nodes, pitch_m):
    """Encode exactly the selected nodes as rectangular GEM fills."""
    dx = ",".join(_number(v*1000) for v in pitch_m)
    if len(set(pitch_m)) == 1:
        dx = _number(pitch_m[0]*1000)
    lines = [f"pa_define({','.join(map(str, nodes.shape))},planar,none,electrostatic,,"
             f"{dx},unit=gu,surface=none)"]
    for z_lo in range(nodes.shape[2]):
        section = nodes[:, :, z_lo]
        if z_lo and np.array_equal(section, nodes[:, :, z_lo-1]):
            continue
        z_hi = z_lo
        while z_hi + 1 < nodes.shape[2] and np.array_equal(section, nodes[:, :, z_hi+1]):
            z_hi += 1
        x_lo = 0
        while x_lo < len(section):
            x_hi = x_lo
            row = section[x_lo]
            while x_hi + 1 < len(section) and np.array_equal(row, section[x_hi+1]):
                x_hi += 1
            edges = np.r_[0, np.flatnonzero(row[:-1] != row[1:]) + 1, len(row)]
            for y_lo, next_y in zip(edges[:-1], edges[1:], strict=True):
                group = row[y_lo]
                if group:
                    box = (x_lo, y_lo, z_lo, x_hi, next_y-1, z_hi)
                    args = ",".join(map(str, box))
                    lines.append(f"e({group}) {{ fill {{ within {{ box3d({args}) }} }} }}")
            x_lo = x_hi + 1
    return "\n".join(lines) + "\n"


def _place_grid(nodes, boundary, label, origin, step):
    plane = boundary.plane
    axis = int(np.argmax(np.abs(plane.normal)))
    row = (plane.center_m[axis]-origin[axis])/step[axis]
    if (np.max(np.abs(np.delete(plane.normal, axis))) > 1e-12
            or abs(row-round(row)) > 1e-9):
        raise ValueError(f"{plane.key} 理想栅必须精确落在单层网格上")
    low, high = (np.rint((point-origin)/step).astype(int) for point in boundary.bounds_m)
    if low[axis] != high[axis]:
        raise ValueError(f"{plane.key} 理想栅超过一层")
    window = tuple(slice(a, b+1) for a,b in zip(low, high))
    area = nodes[window]
    xyz = (a*h+o for a,h,o in zip(np.ogrid[window], step, origin, strict=True))
    u, v, _ = local_xyz(boundary.placement, *xyz)
    if plane.radius_m is not None:
        gap = plane.radius_m-np.hypot(u, v)
    else:
        x, y = plane.half_widths_m
        gap = np.minimum(x-np.abs(u), y-np.abs(v))
    tol = min(step)*1e-9
    mask, interior = (np.broadcast_to(gap >= t, area.shape) for t in (-tol, tol))
    if not interior.any() or area[interior].any() or np.any((area[mask] != 0) & (area[mask] != label)):
        raise ValueError(f"{plane.key} 理想栅缺少空节点或与其他边界重叠")
    for direction in (-1, 1):
        next_row = list(window)
        j = round(row)+direction
        next_row[axis] = slice(j, j+1)
        if nodes[tuple(next_row)][interior].any():
            raise ValueError(f"{plane.key} 理想栅孔径内相邻层被占据")
    area[mask] = label
    return int(interior.sum())


def project_grid(geometry, *, drives=None, ideal_grids=None, required_bores=(), pitch_m=.0005, padding_m=.002,
                 max_memory_bytes=None):
    """Report each detected bore. Only explicitly requested passages must be clear."""
    pitch_m = vector(pitch_m, 3) if np.ndim(pitch_m) else (real64(pitch_m),)*3
    padding_m = real64(padding_m)
    if min(pitch_m) <= 0 or max(pitch_m) > padding_m:
        raise ValueError("the PA needs a positive pitch and at least one node of padding")
    bodies = []
    for name, electrode in members(geometry):
        try:
            inside(electrode.body.shape, 0., 0., 0.)  # Reject unsupported queries before allocating a PA.
            bodies.append((name, electrode, *electrode.body.bounds_m))
        except ValueError as error:
            raise ValueError(f"{name}/{electrode.body.name} 无法直接离散到 SIMION 网格，{error}") from error
    grids = grid_members(() if ideal_grids is None else ideal_grids)
    groups = group_numbers(bodies, grids)
    if drives is None:
        drives = {}
    elif not groups.keys() <= drives.keys():
        raise ValueError("every solid electrode needs a voltage group")
    for key, drive in drives.items():
        if type(key) is not tuple or len(key) != 2 or any(type(v) is not str or not v.strip() for v in key):
            raise ValueError("each drive needs an instance name and a local group")
        if type(drive) not in (StaticDrive, PulseDrive):
            raise ValueError("SIMION accepts static and rectangular electrode drives")
    unsupported = tuple(group for group in drives if group not in groups)
    if drives and ideal_grids is None and not unsupported:
        raise ValueError("须显式声明理想栅，确认无栅时用 ideal_grids=()")
    ideal_groups = tuple(dict.fromkeys((g.plane.instance, g.group) for g in grids))

    boxes = [(lo, hi) for _, _, lo, hi in bodies] + [g.bounds_m for g in grids]
    low, high = np.min(boxes, axis=0)[0], np.max(boxes, axis=0)[1]
    origin = tuple(floor((float(lo)-padding_m)/h)*h for lo,h in zip(low, pitch_m))
    shape = tuple(ceil((float(hi)+padding_m-lo)/h)+1
                  for hi, lo, h in zip(high, origin, pitch_m, strict=True))
    count = prod(shape)
    pa_bytes = 56 + 8*count
    memory_bytes = 8*count
    if max_memory_bytes is not None and memory_bytes > index(max_memory_bytes):
        raise MemoryError(f"SIMION grid {shape} has {count} nodes, estimates {memory_bytes} raster "
                          f"bytes and {pa_bytes} bytes for one PA")
    nodes = np.zeros(shape, dtype=np.uint8)
    node_counts, bore_lines = {}, {}
    origin = np.asarray(origin)
    tol = min(pitch_m) * 1e-9
    for name, electrode, low, high in bodies:
        body = electrode.body
        key = name, body.name
        label = groups[name, electrode.group]
        lower = np.ceil((low-origin-tol)/pitch_m).astype(int)
        upper = np.floor((high-origin+tol)/pitch_m).astype(int)
        cells = 0
        # Slice the 3-D grid to bound scratch memory for slanted solids.
        for start in range(lower[2], upper[2]+1, 16):
            slices = (slice(lower[0], upper[0]+1), slice(lower[1], upper[1]+1),
                      slice(start, min(start+16, upper[2]+1)))
            target = nodes[slices]
            axes = (a*h+o for a, h, o in zip(np.ogrid[slices], pitch_m, origin, strict=True))
            xyz = local_xyz(body.placement, *axes)
            mask = np.broadcast_to(inside(body.shape, *xyz, tolerance_m=tol), target.shape)
            if np.any((target[mask] != 0) & (target[mask] != label)):
                raise ValueError(f"{name}/{body.name} shares nodes with another voltage group")
            cells += np.count_nonzero(mask)
            target[mask] = label
        if not cells:
            raise ValueError(f"{name}/{body.name} disappears on the requested grid")
        node_counts[key] = cells
        hole = bore(body.shape)
        if hole is not None:
            ends = body.placement.position([[0, 0, 0], [0, 0, hole.length_m]])
            ijk = np.rint((ends-origin)/pitch_m).astype(int)
            count = 1 + np.max(np.abs(ijk[1]-ijk[0]))
            bore_lines[key] = np.rint(np.linspace(*ijk, count)).astype(int)
    open_bores = {key: int(np.count_nonzero(nodes[tuple(line.T)] == 0))
                  for key, line in bore_lines.items()}
    for key in required_bores:
        if key not in bore_lines or open_bores[key] != len(bore_lines[key]):
            raise ValueError(f"unverified or blocked through-bore {key}")

    grid_counts = {g.plane.key: _place_grid(nodes, g, groups[g.plane.instance, g.group], origin, pitch_m)
                   for g in grids}
    baseline, intervals = {}, {}
    for group, label in groups.items() if drives else ():
        drive = drives[group]
        if isinstance(drive, StaticDrive):
            baseline[label] = float(drive.amplitude_v)
        elif isinstance(drive, PulseDrive):
            baseline[label] = float(drive.bias_v)
            if drive.amplitude_v:
                intervals.setdefault((drive.start_s, drive.stop_s), {})[label] = float(drive.amplitude_v)
    pulses = tuple(PulseResponse(*interval, dict.fromkeys(baseline, 0.) | entries)
                   for interval, entries in sorted(intervals.items()))
    nodes.setflags(write=False)
    gem = _node_gem(nodes, pitch_m)
    if not drives:
        gem = f"{_GEOMETRY_ONLY_PREFIX}missing drives\n{gem}"
    elif unsupported:
        missing = ", ".join(f"{instance}/{group}" for instance, group in unsupported)
        gem = f"{_GEOMETRY_ONLY_PREFIX}{missing}\n{gem}"
    return GridProjection(gem, tuple(map(float, origin)), pitch_m, nodes,
                        groups, node_counts, open_bores, baseline, pulses,
                        grid_counts, ideal_groups, unsupported)


def _array_spec(projection):
    """Only decode the two pa_define layouts emitted by this adapter."""
    if isinstance(projection, GridProjection):
        return projection.gem, projection.groups, projection.nodes.shape, projection.pitch_m
    if isinstance(projection, StlProjection):
        gem, groups = projection.gem, projection.groups
    else:
        gem, groups = projection
    fields = gem.split("pa_define(", 1)[1].split(")", 1)[0].split(",")
    shape = tuple(map(int, fields[:3]))
    pitch = tuple(float(v)*1e-3 for v in fields[7:10])
    return gem, groups, shape, pitch


def verify_geometry(path, projection):
    """Stream a newly converted PA#. Return counts by electrode group, excluding free nodes."""
    import struct

    _, groups, shape, pitch_m = _array_spec(projection)
    if set(groups.values()) != set(range(1, len(groups)+1)):
        raise ValueError("电势组与 GEM 编号不一一对应")
    counts = np.zeros(len(groups)+1, dtype=np.int64)
    with path.open("rb") as stream:
        mode,sym,maximum,nx,ny,nz,flags,*pitch = struct.unpack("<iidiiiiddd",stream.read(56))
        if (mode,sym,nx,ny,nz)!=(-2,1,*shape) or flags & 7 or not 0 < maximum < np.inf:
            raise ValueError("原生网格与完整三维装配不符")
        np.testing.assert_allclose(pitch,np.multiply(pitch_m, 1000),rtol=0,atol=1e-12)
        for z in range(nz):
            data = np.frombuffer(stream.read(nx*ny*8),dtype="<f8").reshape(ny,nx)
            if isinstance(projection, GridProjection):
                expected = projection.nodes[:,:,z].T
                np.testing.assert_array_equal(data,np.where(expected,expected+2*maximum,0.))
            labels = data[data != 0] - 2*maximum
            if not np.all((labels >= 1) & (labels < len(counts)) & (labels == np.floor(labels))):
                raise ValueError(f"PA 第 {z} 层出现未映射的电极或非零自由节点")
            counts += np.bincount(labels.astype(int), minlength=len(counts))
        if stream.read(1):
            raise ValueError("PA 多出未映射的节点")
    result = {key: int(counts[i]) for key, i in groups.items()}
    for key, n in result.items():
        if not n:
            raise ValueError(f"电势组 {key} 在原生网格中消失")
    return result


def convert_geometry(run, projection):
    """Convert generated GEM without Refine or Fly. Validate before publication."""
    from hashlib import sha256

    binary = _absolute(run.simion)
    gem, _, shape, _ = _array_spec(projection)
    key = sha256((run.fingerprint(binary)+gem).encode("ascii")).hexdigest()

    def prepare(work):
        if isinstance(projection, StlProjection):
            projection.require_field_support()
        path = work/"geometry.gem"
        _write(path,gem)
        return [binary,"--nogui","--noprompt","gem2pa",path,work/"geometry.pa#"]

    return run.native("prepare", "grid-gem/"+key, prepare,
                      validate=lambda work: verify_geometry(work/"geometry.pa#", projection),
                      space={run.root: 56 + 8*prod(shape) + len(gem)})
