"""Native SIMION 8.2 CSG in mm. PA coordinates have one explicit experiment origin."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from itertools import chain, product
from math import atan2, ceil, degrees, hypot, prod
from types import MappingProxyType

import numpy as np

from ...fields.wiring import Channel, channel_key
from ...geometry.curves import Line, polyline_m
from ...geometry.electrodes import definition_signature, grid_members, members
from ...geometry.placement import Placement
from ...geometry.solids import (
    Boolean, Box, ConvexPolyhedron, Cylinder, EllipticCylinder, Extrude,
    Frustum, Moved, Revolve, Sweep, bore, half_widths,
)
from ...physics.quantities import integer, real64, vector
from ..desktop import file_stamp
from .inputs import _absolute, _GEOMETRY_ONLY_PREFIX


def group_numbers(bodies, grids=()):
    keys = dict.fromkeys((instance, e.group) for instance, e, *_ in bodies)
    keys.update(dict.fromkeys((g.plane.instance, g.group) for g in grids))
    if not 1 <= len(keys) <= 127:
        raise ValueError("SIMION 电极须对应 1 至 127 个电势组")
    return MappingProxyType({key: i for i, key in enumerate(keys, 1)})


def numbered_voltages(groups, voltages_v):
    """Translate a complete named setting exactly once at the software boundary."""
    if (not groups or set(groups) != set(voltages_v)
            or set(map(integer, groups.values())) != set(range(1, len(groups)+1))):
        raise ValueError("每个电势组须逐一对应，包括零伏组")
    return {int(i): real64(voltages_v[channel_key(k)]) for k, i in groups.items()}


def _mm(values):
    return ",".join(format(float(v)*1000, ".15g") for v in values)


def _grid(extent_m, pitch_m, surface="none", *, shape=None):
    if surface not in ("none", "fractional"):
        raise ValueError("整张 PA 须明确选择 none 或 fractional")
    steps = vector(pitch_m, 3) if np.ndim(pitch_m) else (real64(pitch_m),)*3
    if min(steps) <= 0 or min(extent_m) <= 0:
        raise ValueError("格距和计算区域须为正")
    if shape is None:
        shape = (ceil(size/step)+1 for size, step in zip(extent_m, steps, strict=True))
    shape = ",".join(map(str, shape))
    return f"pa_define({shape},planar,none,electrostatic,,{_mm(steps)},surface={surface})"


def _placed(text, pose):
    r = pose.rotation
    radial = hypot(r[0, 0], r[1, 0])
    y = atan2(-r[2, 0], radial)
    if radial < 1e-15:
        x, z = 0., atan2(-r[0, 1], r[1, 1])
    else:
        x, z = atan2(r[2, 1], r[2, 2]), atan2(r[1, 0], r[0, 0])
    for axis, angle in zip("xyz", (x, y, z)):
        if angle:
            text = f"rotate_{axis}({degrees(angle):.17g}) {{ {text} }}"
    if pose.translation_m.any():
        text = f"locate({_mm(pose.translation_m)}) {{ {text} }}"
    return text


def _bands(points):
    """Split long monotone profiles at shared chords for the legacy GEM parser."""
    if len(points) <= 48:
        yield points
        return
    for axis in (0, 1):
        split = np.median(points[:-1, axis])
        lower = points[:, axis] <= split
        if np.count_nonzero(lower[1:] != lower[:-1]) != 2:
            continue
        halves = [[], []]
        for a, b in zip(points[:-1], points[1:]):
            side = int(a[axis] <= split)
            halves[side].append(a)
            if side != int(b[axis] <= split):
                mid = a+(b-a)*((split-a[axis])/(b[axis]-a[axis]))
                for half in halves:
                    half.append(mid)
        if max(map(len, halves)) >= len(points)-1:
            continue
        for half in halves:
            closed = np.array([*half, half[0]])
            keep = np.r_[True, (np.diff(closed, axis=0) != 0).any(axis=1)]
            yield from _bands(closed[keep])
        return
    raise ValueError("长轮廓无法沿单一截弦拆分，须核对其他离散途径")


def _atoms(shape, pose, tol):
    if isinstance(shape, Cylinder):
        ends = pose.position([[0, 0, 0], [0, 0, shape.length_m]])
        yield f"cylinder3d({_mm((*ends.flat, shape.radius_m))})"
        return
    if isinstance(shape, Box):
        a, b = half_widths(shape)
        text = f"box3d({_mm((-a,-b,0,a,b,shape.length_m))})"
    elif isinstance(shape, EllipticCylinder):
        # GEM cylinder extends from the specified z towards negative z.
        text = f"cylinder(0,0,{_mm((shape.length_m, *half_widths(shape), shape.length_m))})"
    elif isinstance(shape, Frustum):
        h = shape.length_m
        coords = _mm((0,0, 0,shape.bottom_m, h,shape.top_m, h,0, 0,0))
        text = f"revolve_zx() {{ polyline({coords}) }}"
    elif isinstance(shape, ConvexPolyhedron):
        terms = []
        for a,b,c,d in dict.fromkeys(shape.planes):
            point = _mm((-a*d, -b*d, -c*d))
            terms.append(f"half_space({point},{a},{b},{c})")
        text = " ".join(terms)
    elif isinstance(shape, (Extrude, Revolve)):
        profile = shape.profile
        if all(isinstance(seg, Line) for seg in profile.segments):
            points = np.array([seg.start_m for seg in profile.segments]+[profile.segments[0].start_m])
        else:
            if tol is None:
                raise ValueError("曲线轮廓必须明确允许离散并给出 deflection_m")
            points = polyline_m(profile, deflection_m=tol)
            points[-1] = points[0]
        if isinstance(shape, Revolve):
            if np.min(points[:, 0]) < 0:
                raise ValueError("旋转截面不得穿过轴线")
            points = points[:, ::-1]
            op = "revolve_zx()"
        else:
            op = f"extrude_xy(0,{_mm([shape.length_m])})"
        for band in _bands(points):
            if len(band) < 4:
                raise ValueError("离散轮廓退化")
            yield _placed(f"{op} {{ polyline({_mm(band.flat)}) }}", pose)
        return
    else:
        raise ValueError(f"{type(shape).__name__} 无原生 GEM 实现，须单独确认网格或 STL")
    yield _placed(text, pose)


def _terms(shape, pose, tol, negative=False):
    """A union of fills. Each fill intersects positives and excludes negatives."""
    if isinstance(shape, Moved):
        return _terms(shape.shape, pose.compose(shape.placement), tol, negative)
    if isinstance(shape, Boolean):
        parts = [_terms(shape.base, pose, tol, negative)]
        for tool in shape.tools:
            if tool is bore(shape):
                # Extend the cutter beyond both ends so notin_inside leaves no end caps.
                h = tool.length_m
                shifted = pose.compose(Placement(translation_m=(0., 0., -h)))
                atom, = _atoms(replace(tool, length_m=3*h), shifted, tol)
                parts.append([[("within" if negative else "notin_inside", atom)]])
            else:
                parts.append(_terms(tool, pose, tol, negative != (shape.operation == "difference")))
        union = shape.operation == "union"
    else:
        op = "notin_inside_or_on" if negative else "within"
        parts = [[[(op, atom)]] for atom in _atoms(shape, pose, tol)]
        union = True
    combine = union != negative
    if (sum if combine else prod)(map(len, parts)) > 4096:
        raise ValueError("布尔展开超过 4096 个 GEM 填充项，请改用受控网格")
    if combine:
        return list(chain.from_iterable(parts))
    return [list(chain.from_iterable(choice)) for choice in product(*parts)]


def _native_member(instance, electrode, label, frame, extent, deflection_m, surface, *, crop=False):
    origin = -frame.translation_m
    body = electrode.body
    try:
        low, high = body.bounds_m
    except ValueError as error:
        raise ValueError(f"{instance}/{body.name} 请单独确认 STL 转换，{error}") from error
    if not crop and (np.any(low < origin-1e-14) or np.any(high > origin+extent+1e-14)):
        raise ValueError(f"电极 {instance}/{body.name} 超出计算区域")
    try:
        terms = _terms(body.shape, frame.compose(body.placement), deflection_m)
    except ValueError as error:
        raise ValueError(f"{instance}/{body.name}，{error}") from error
    # Plain within in surface=none expands the electrode by up to half a grid step.
    include = "within_inside_or_on" if surface == "none" else "within"
    for term in terms:
        positive = " ".join(s for op,s in term if op == "within")
        holes = "".join(f" {op} {{ {s} }}" for op,s in term if op != "within")
        if not positive:
            raise ValueError("GEM 填充缺少有界实体")
        yield f"e({label}) {{ fill {{ {include} {{ {positive} }}{holes} }} }}"


def owner_map(bodies, groups, origin, grids=(), *, pa_bounds=None, occupied=None):
    """PA-local bounds constrain ownership of a labelled node, never prove contact."""
    rows = []
    for instance, e, *_ in bodies:
        key = instance, e.body.name
        box = pa_bounds.get(key) if pa_bounds else None
        if box is None:
            box = np.asarray(e.body.bounds_m)-origin
        rows.append([groups[instance, e.group], *key, "electrode", *box.tolist()])
        if occupied and key in occupied:
            rows[-1].append(occupied[key])
    rows.extend([groups[g.plane.instance, g.group], *g.plane.key, "wall",
                 *(np.asarray(g.bounds_m)-origin).tolist()] for g in grids)
    return "; msdesign owners " + json.dumps(rows, allow_nan=False, separators=(",", ":")) + "\n"


def native_gem(geometry, *, pitch_m, extent_m, origin_m=(0., 0., 0.), surface, deflection_m=None, ideal_grids=None):
    """Translate solids, independently of any instrument or voltage waveform."""
    extent = vector(extent_m, 3)
    origin = np.asarray(vector(origin_m, 3))
    lines = [_grid(extent, pitch_m, surface)]
    if ideal_grids is None:
        lines.insert(0, _GEOMETRY_ONLY_PREFIX+"undeclared grid boundaries")
    elif grid_members(ideal_grids):
        raise ValueError("理想栅须用 project_grid 的单层节点投影，不能混用 fractional")
    bodies = members(geometry)
    groups = group_numbers(bodies)
    frame = Placement(translation_m=-origin)
    for instance, electrode in bodies:
        label = groups[instance, electrode.group]
        lines.extend(_native_member(instance, electrode, label, frame, extent, deflection_m, surface))
    return "\n".join(lines)+"\n"+owner_map(bodies, groups, origin), groups


@dataclass(frozen=True)
class StlProjection:
    gem: str
    groups: Mapping[Channel, int]
    files: tuple

    def require_field_support(self, *, watch=file_stamp):
        if self.gem.startswith(_GEOMETRY_ONLY_PREFIX):
            raise ValueError(self.gem.splitlines()[0])
        self.check_files(watch)

    def check_files(self, watch):
        for path, state in self.files:
            if tuple(watch(path) or ()) != state:
                raise ValueError(f"STL changed after projection: {path}")


def stl_gem(geometry, directory, *, pitch_m, extent_m, origin_m, surface,
            deflection_m, angle_rad, ideal_grids, identify, mesh_keys=None):
    """Use a verified placed STL package directly. No second placement or resampling."""
    if ideal_grids is None or grid_members(ideal_grids):
        raise ValueError("STL 不能代替理想栅，确认无栅时用 ideal_grids=()")
    root = _absolute(directory)
    index = json.loads((root/"geometry.json").read_text(encoding="utf-8"))
    bodies = members(geometry)
    groups = group_numbers(bodies)
    if (index["unit"] != "mm" or index["coordinates"] != "as_placed"
            or index["scope"] != "solid_electrodes_only" or index["model"] != geometry.name
            or not 0 < real64(index["deflection_m"]) <= real64(deflection_m)
            or not 0 < real64(index["angle_rad"]) <= real64(angle_rad) < np.pi):
        raise ValueError("STL 交付坐标或精度不符合请求")
    frame = Placement(translation_m=-np.array(vector(origin_m, 3)))
    extent = vector(extent_m, 3)
    lines = [_grid(extent, pitch_m, surface)]
    files, pa_bounds = [], {}
    # An explicit subset allows a complex part to share a PA with analytical electrodes.
    keys = geometry.groups.keys() if mesh_keys is None else set(mesh_keys)
    if not keys or keys - geometry.groups.keys() or len(keys) != len(index["members"]):
        raise ValueError("STL 交付集合与指定实体不一致")
    for instance, e in bodies:
        if (instance, e.body.name) not in keys:
            label = groups[instance, e.group]
            lines.extend(_native_member(instance, e, label, frame, extent, deflection_m, surface))
            continue
        i = len(files)+1
        row = index["members"][i-1]
        if (row["instance"], row["body"], row["group"], row["number"], row["file"], row["definition"]) != (
                instance, e.body.name, e.group, i, f"electrode-{i}.stl", definition_signature(e.body)):
            raise ValueError("STL 实体、位姿或电势组不符")
        path = root / row["file"]
        state = file_stamp(path)
        if identify(path) != row["sha256"] or file_stamp(path) != state:
            raise ValueError(f"STL content mismatch: {path}")
        files.append((path, tuple(state)))
        shape = e.body.shape
        while isinstance(shape, Moved):
            shape = shape.shape
        # A wire at most one cell across can disappear between adjacent PA nodes.
        if isinstance(shape, Sweep) and np.max(pitch_m) >= 2*shape.radius_m:
            reason = f"{instance}/{e.body.name}: PA pitch must be smaller than the sweep diameter"
            lines.insert(0, _GEOMETRY_ONLY_PREFIX+reason)
        box = frame.position(row["bounds_m"])
        pa_bounds[instance, e.body.name] = box
        low, high = box
        if np.any(low < -1e-14) or np.any(high > np.array(extent)+1e-14) or np.any(low >= high):
            raise ValueError(f"STL {instance}/{e.body.name} 超出计算区域")
        part = _placed(f'stl("{path.as_posix()}")', frame)
        lines.append(f'e({groups[instance, e.group]}) {{ {part} }} ; {row["sha256"]}')
    owners = owner_map(bodies, groups, origin_m, pa_bounds=pa_bounds)
    return StlProjection("\n".join(lines)+"\n"+owners, groups, tuple(files))


def plate_gem(*, pitch_m, width_m, gap_m, backing_m, groups=(("plates", "lower"), ("plates", "upper"))):
    """Ordered parallel electrodes along z with solid backing only at the last plane."""
    width, gap, backing = vector((width_m, gap_m, backing_m), 3)
    keys = tuple(map(channel_key, groups))
    if min(width, gap, backing) <= 0 or not 2 <= len(keys) <= 127 or len(set(keys)) != len(keys):
        raise ValueError("平板尺寸须为正，须依次给出 2 至 127 个独立电势组")
    end = (len(keys)-1)*gap+backing
    lines = [_grid((width, width, end), pitch_m)]
    owners = []
    for i, key in enumerate(keys, 1):
        a = (i-1)*gap
        b = end if i == len(keys) else a
        box = _mm((0, 0, a, width, width, b))
        lines.append(f"e({i}) {{ fill {{ within {{ box3d({box}) }} }} }}")
        owners.append([i, *key, "electrode", [0,0,a], [width,width,b]])
    lines.append("; msdesign owners " + json.dumps(owners))
    return "\n".join(lines)+"\n", MappingProxyType({key: i for i, key in enumerate(keys, 1)})
