"""SIMION node geometry and shared-clock drive for the OA–reflectron assembly."""

from dataclasses import dataclass, replace
from math import ceil, floor, prod
from operator import index

import numpy as np

from . import _number
from ...fields.drive import PulseDrive, StaticDrive


_GEOMETRY_ONLY_PREFIX = "; MSDesign SR geometry only: "


@dataclass(frozen=True)
class PulseResponse:
    start_s: float
    stop_s: float
    voltages_v: dict


@dataclass(frozen=True)
class SRProjection:
    gem: str
    origin_m: tuple
    pitch_m: float
    nodes: np.ndarray
    groups: dict
    node_counts: dict
    open_bores: dict
    planes: tuple
    baseline_v: dict
    pulses: tuple
    ideal_groups: tuple
    unsupported_groups: tuple

    def require_field_support(self):
        """Reject field or flight preparation when active electrical groups are absent."""
        if self.unsupported_groups:
            missing = ", ".join(f"{instance}/{group}" for instance, group in self.unsupported_groups)
            raise ValueError(f"SR SIMION has no electrical boundary for: {missing}")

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


def _width(profile):
    return profile if isinstance(profile, tuple) else (profile, profile)


def _body_bounds(body, shift):
    center = np.r_[body.center_m, 0.] + shift
    widths = _width(body.outer)
    low, high = center.copy(), center.copy()
    low[:2] -= widths
    high[:2] += widths
    low[2] += body.z_min_m
    high[2] += body.z_max_m
    return center, low, high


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


def project_sr(instrument, *, pitch_m=.0005, padding_m=.002, max_memory_bytes=None):
    """Project aligned translated solids to a single uniform SI grid.

    The PA represents volume electrodes, including the mechanical detector.
    Ideal planes have no metal nodes, and the detector's observation plane
    remains a separate output. This projection has no separate numerical
    absorption layer. The mask and straight bore paths are checked offline.
    Check require_field_support before native Refine or Fly. The optional
    memory limit applies to an estimate of the raster and its scratch arrays.
    Native fields and splats need separate checks.
    """
    if not np.isfinite((pitch_m, padding_m)).all() or not 0 < pitch_m <= padding_m:
        raise ValueError("the PA needs a positive pitch and at least one node of padding")
    bodies, planes, drives = [], [], {}
    for name, component, pose in instrument.instances:
        if not np.allclose(pose.rotation, np.eye(3), rtol=0, atol=1e-12):
            raise ValueError("SR SIMION projection requires aligned instance axes")
        shift = pose.translation_m
        for body in component.electrodes:
            bodies.append((name, body, shift, *_body_bounds(body, shift)))
        planes.extend(replace(plane, center_m=tuple(np.asarray(plane.center_m)+shift[:2]),
                              z_m=plane.z_m+shift[2], instance=name)
                      for plane in component.planes)
        drives.update({(name, group): instrument.drives.get(group, StaticDrive(voltage))
                       if name == "oa" else StaticDrive(voltage)
                       for group, voltage in component.potentials_v.items()})
    if not bodies:
        raise ValueError("SR SIMION projection requires solid electrodes")
    groups = {name: index for index, name in enumerate(
        dict.fromkeys((name, body.group) for name, body, *_ in bodies), 1)}
    if len(groups) > 127:
        raise ValueError("SR SIMION projection supports up to 127 electrode groups")
    if any(group not in drives for group in groups):
        raise ValueError("every solid electrode needs a voltage group")
    if set(instrument.drives) - {group for name, group in drives if name == "oa"}:
        raise ValueError("drive group does not belong to this OA")

    for drive in drives.values():
        if not isinstance(drive, (StaticDrive, PulseDrive)):
            raise ValueError("SR SIMION accepts static and rectangular electrode drives")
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
        raise MemoryError(f"SR grid {shape} has {count} nodes, estimates {memory_bytes} raster "
                          f"bytes and {pa_bytes} bytes for one PA")
    nodes = np.zeros(shape, dtype=np.uint8)
    node_counts, bore_lines = {}, {}
    origin = np.asarray(origin)
    tol = pitch_m * 1e-9
    for name, body, shift, center, low, high in bodies:
        lower = np.ceil((low-origin-tol)/pitch_m).astype(int)
        upper = np.floor((high-origin+tol)/pitch_m).astype(int)
        slices = tuple(slice(a, b+1) for a,b in zip(lower, upper, strict=True))
        target = nodes[slices]
        x, y, z = np.ogrid[slices]
        x, y, z = (grid*pitch_m+o for grid,o in zip((x,y,z), origin, strict=True))
        dx, dy = abs(x-center[0]), abs(y-center[1])

        def distance(profile):
            if isinstance(profile, tuple):
                return np.maximum(dx-profile[0], dy-profile[1])
            return np.hypot(dx, dy)-profile

        mask = np.broadcast_to(distance(body.outer) <= tol, target.shape).copy()
        if body.inner is not None:
            mask &= distance(body.inner) >= -tol
            ix, iy = np.rint((center[:2]-origin[:2])/pitch_m).astype(int)
            bore_lines[name, body.name] = (ix, iy, slices[2])
        for cut_center, cut_size in body.cuts_m:
            cx,cy,cz = np.asarray(cut_center)+shift
            a,b,c = np.asarray(cut_size)/2 + tol
            mask &= ~((abs(x-cx)<=a) & (abs(y-cy)<=b) & (abs(z-cz)<=c))
        label = groups[name, body.group]
        if not np.any(mask):
            raise ValueError(f"{name}/{body.name} disappears on the requested grid")
        if np.any((target[mask] != 0) & (target[mask] != label)):
            raise ValueError(f"{name}/{body.name} shares nodes with another voltage group")
        node_counts[name, body.name] = int(np.count_nonzero(mask))
        target[mask] = label
    open_bores = {name: int(np.count_nonzero(nodes[ix,iy,span] == 0))
                  for name, (ix,iy,span) in bore_lines.items()}
    if any(open_bores[name] != span.stop-span.start
           for name, (_, _, span) in bore_lines.items() if not name[1].startswith("shield_")):
        raise ValueError("an electrode blocks a through-bore on the grid")

    baseline, intervals = {}, {}
    for group, label in groups.items():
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
    if unsupported:
        missing = ", ".join(f"{instance}/{group}" for instance, group in unsupported)
        gem = f"{_GEOMETRY_ONLY_PREFIX}{missing}\n{gem}"
    return SRProjection(gem, tuple(map(float, origin)), pitch_m, nodes,
                        groups, node_counts, open_bores, tuple(planes), baseline, pulses,
                        ideal_groups, unsupported)


def convert_geometry(run, projection):
    """仅离散实体，不求场。逐层核实 SIMION 原生电极编号和空节点。"""
    from hashlib import sha256
    import struct
    from . import _absolute, _write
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
    return run.native("prepare", "sr-gem/"+key, prepare, validate=verify,
                      space={run.root: pa_bytes+len(projection.gem)})
