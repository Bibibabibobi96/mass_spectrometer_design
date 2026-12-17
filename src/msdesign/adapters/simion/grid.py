"""Rasterize placed electrodes on a Cartesian lattice, with optional drive bindings."""

from dataclasses import dataclass
from math import ceil, floor, prod
from operator import index

import numpy as np

from ...fields.drive import PulseDrive, StaticDrive
from ...geometry.electrodes import members
from ...geometry.solids import bore, inside, local_xyz
from ...physics.quantities import real64
from .geometry import group_numbers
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
    pitch_m: float
    nodes: np.ndarray
    groups: dict
    node_counts: dict
    open_bores: dict
    baseline_v: dict
    pulses: tuple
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
    dx = pitch_m * 1000
    lines = [f"pa_define({','.join(map(str, nodes.shape))},planar,none,electrostatic,,"
             f"{_number(dx)},unit=gu,surface=none)"]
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


def project_grid(geometry, *, drives=None, required_bores=(), pitch_m=.0005, padding_m=.002,
                 max_memory_bytes=None):
    """Report each detected bore. Only explicitly requested passages must be clear."""
    pitch_m, padding_m = real64(pitch_m), real64(padding_m)
    if not np.isfinite((pitch_m, padding_m)).all() or not 0 < pitch_m <= padding_m:
        raise ValueError("the PA needs a positive pitch and at least one node of padding")
    bodies = []
    for name, electrode in members(geometry):
        try:
            bodies.append((name, electrode, *electrode.body.bounds_m))
        except ValueError as error:
            raise ValueError(f"{name}/{electrode.body.name} 无法直接离散到 SIMION 网格，{error}") from error
    groups = group_numbers(bodies)
    if drives is None:
        drives = {}
    elif not groups.keys() <= drives.keys():
        raise ValueError("every solid electrode needs a voltage group")
    for key, drive in drives.items():
        if type(key) is not tuple or len(key) != 2 or any(type(v) is not str or not v.strip() for v in key):
            raise ValueError("each drive needs an instance name and a local group")
        if type(drive) not in (StaticDrive, PulseDrive):
            raise ValueError("SIMION accepts static and rectangular electrode drives")
    ideal_groups = tuple(group for group in drives if group not in groups)
    unsupported = tuple(group for group in ideal_groups if drives[group].amplitude_v
                        or (isinstance(drives[group], PulseDrive) and drives[group].bias_v))

    low = np.min([body[-2] for body in bodies], axis=0)
    high = np.max([body[-1] for body in bodies], axis=0)
    origin = tuple(floor((float(lo)-padding_m)/pitch_m)*pitch_m for lo in low)
    shape = tuple(ceil((float(hi)+padding_m-lo)/pitch_m)+1
                  for hi, lo in zip(high, origin, strict=True))
    count = prod(shape)
    pa_bytes = 56 + 8*count
    memory_bytes = 8*count
    if max_memory_bytes is not None and memory_bytes > index(max_memory_bytes):
        raise MemoryError(f"SIMION grid {shape} has {count} nodes, estimates {memory_bytes} raster "
                          f"bytes and {pa_bytes} bytes for one PA")
    nodes = np.zeros(shape, dtype=np.uint8)
    node_counts, bore_lines = {}, {}
    origin = np.asarray(origin)
    tol = pitch_m * 1e-9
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
            axes = (a*pitch_m+o for a, o in zip(np.ogrid[slices], origin, strict=True))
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
                        ideal_groups, unsupported)


def convert_geometry(run, projection):
    """仅离散实体，不求场。逐层核实 SIMION 原生电极编号和空节点。"""
    from hashlib import sha256
    import struct

    binary = _absolute(run.simion)
    key = sha256((run.fingerprint(binary)+projection.gem).encode("ascii")).hexdigest()

    def prepare(work):
        path = work/"geometry.gem"
        _write(path,projection.gem)
        return [binary,"--nogui","--noprompt","gem2pa",path,work/"geometry.pa#"]

    def verify(work):
        with (work/"geometry.pa#").open("rb") as stream:
            mode,sym,maximum,nx,ny,nz,flags,*pitch = struct.unpack("<iidiiiiddd",stream.read(56))
            if (mode,sym,nx,ny,nz)!=(-2,1,*projection.nodes.shape) or flags & 7:
                raise ValueError("原生网格与完整三维装配不符")
            np.testing.assert_allclose(pitch,projection.pitch_m*1000,rtol=0,atol=1e-12)
            for section in projection.nodes.transpose(2,1,0):
                data = np.frombuffer(stream.read(nx*ny*8),dtype="<f8").reshape(ny,nx)
                np.testing.assert_array_equal(data,np.where(section,section+2*maximum,0.))
            if stream.read(1):
                raise ValueError("PA 多出未映射的节点")
    pa_bytes = 56 + 8*int(projection.nodes.size)
    return run.native("prepare", "grid-gem/"+key, prepare, validate=verify,
                      space={run.root: pa_bytes+len(projection.gem)})
