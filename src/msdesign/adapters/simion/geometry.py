"""Native SIMION 8.2 CSG in mm. PA coordinates have one explicit experiment origin."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from itertools import chain, product
from math import atan2, ceil, degrees, hypot, prod, ulp
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ...fields.wiring import Channel, channel_key
from ...geometry.curves import Line, Path as Profile, polyline_m
from ...geometry.electrodes import definition_signature, grid_members, members, potential_groups
from ...geometry.extent import Extent
from ...geometry.placement import Placement
from ...geometry.solids import (
    Boolean, Box, ConvexPolyhedron, Cylinder, EllipticCylinder, Extrude,
    Frustum, Moved, Revolve, Sweep, bore, bounds_m, half_widths, recess_meridian,
)
from ...physics.quantities import array64, boolean, integer, real64, vector
from ..desktop import file_stamp
from .inputs import _absolute, _GEOMETRY_ONLY_PREFIX


def group_numbers(bodies, grids=()):
    keys = potential_groups(bodies, grids)
    if not 1 <= len(keys) <= 127:
        raise ValueError("SIMION requires 1 to 127 potential groups")
    return MappingProxyType({key: i for i, key in enumerate(keys, 1)})


def numbered_voltages(groups, voltages_v):
    """Translate a complete named setting exactly once at the software boundary."""
    if (not groups or set(groups) != set(voltages_v)
            or set(map(integer, groups.values())) != set(range(1, len(groups)+1))):
        raise ValueError("Map every group including zero volts")
    return {int(i): real64(voltages_v[channel_key(k)]) for k, i in groups.items()}


def _mm(values):
    return ",".join(format(float(v)*1000, ".15g") for v in values)


def _ceil_grid(value):
    """Absorb four arithmetic roundoffs at a grid line, never a physical clearance."""
    return ceil(value - 4 * ulp(value))


def _grid(extent_m, pitch_m, surface="none", *, shape=None, mirror_x=False):
    if surface not in ("none", "fractional"):
        raise ValueError("Choose none or fractional for the entire PA")
    steps = vector(pitch_m, 3) if np.ndim(pitch_m) else (real64(pitch_m),)*3
    if min(steps) <= 0 or min(extent_m) <= 0:
        raise ValueError("Pitch and domain must be positive")
    if shape is None:
        shape = (_ceil_grid(size/step)+1 for size, step in zip(extent_m, steps, strict=True))
    shape = ",".join(map(str, shape))
    if type(mirror_x) is not bool:
        raise TypeError("Specify the PA reflection explicitly")
    mirror = "x" if mirror_x else "none"
    return f"pa_define({shape},planar,{mirror},electrostatic,,{_mm(steps)},surface={surface})"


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
    raise ValueError("Long contour needs another discretization method")


def _atoms(shape, pose, tol):
    if isinstance(shape, Cylinder):
        ends = pose.position([[0, 0, 0], [0, 0, shape.length_m]])
        yield f"cylinder3d({_mm((*ends.flat, shape.radius_m))})", bounds_m(shape, pose)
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
                raise ValueError("Curves require explicit discretization approval and deflection_m")
            points = polyline_m(profile, deflection_m=tol)
            points[-1] = points[0]
        if isinstance(shape, Revolve):
            if np.min(points[:, 0]) < 0:
                raise ValueError("Revolved profile crosses axis")
            points = points[:, ::-1]
            op = "revolve_zx()"
        else:
            op = f"extrude_xy(0,{_mm([shape.length_m])})"
        for band in _bands(points):
            if len(band) < 4:
                raise ValueError("Degenerate discretized profile")
            if isinstance(shape, Revolve):
                z, r = band.T
                offset = Placement(translation_m=(0., 0., z.min()))
                box = bounds_m(Cylinder(r.max(), np.ptp(z)), pose.compose(offset))
            else:
                vertices = pose.position(np.c_[band, np.zeros(len(band))])
                top = vertices + shape.length_m * pose.rotation[:, 2]
                box = np.minimum(vertices, top).min(axis=0), np.maximum(vertices, top).max(axis=0)
            yield _placed(f"{op} {{ polyline({_mm(band.flat)}) }}", pose), box
        return
    else:
        raise ValueError(f"No native GEM for {type(shape).__name__}, verify grid or STL")
    yield _placed(text, pose), bounds_m(shape, pose)


def _terms(shape, pose, tol, negative=False):
    """A union of fills. Each fill intersects positives and excludes negatives."""
    if isinstance(shape, Moved):
        return _terms(shape.shape, pose.compose(shape.placement), tol, negative)
    if isinstance(shape, Boolean):
        if profile := recess_meridian(shape):
            return _terms(Revolve(Profile.polygon(*profile)), pose, tol, negative)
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
        raise ValueError("Boolean expansion exceeds 4096 GEM fills, use controlled grid")
    if combine:
        return list(chain.from_iterable(parts))
    return [list(chain.from_iterable(choice)) for choice in product(*parts)]


def _native_member(instance, electrode, label, frame, extent, deflection_m, surface, *, crop=False):
    origin = -frame.translation_m
    body = electrode.body
    try:
        low, high = body.bounds_m
    except ValueError as error:
        raise ValueError(f"{instance}/{body.name} requires verified STL conversion, {error}") from error
    if not crop and (np.any(low < origin-1e-14) or np.any(high > origin+extent+1e-14)):
        raise ValueError(f"Electrode {instance}/{body.name} outside domain")
    try:
        terms = _terms(body.shape, frame.compose(body.placement), deflection_m)
    except ValueError as error:
        raise ValueError(f"{instance}/{body.name}, {error}") from error
    # Plain within in surface=none expands the electrode by up to half a grid step.
    include = "within_inside_or_on" if surface == "none" else "within"
    emitted = False
    for term in terms:
        positive = [atom for op, atom in term if op == "within"]
        if not positive:
            raise ValueError("GEM fill lacks bounded solid")
        # GEM rejects an empty intersection, even inside a union of valid fills.
        # Prune only strictly disjoint positive bounds. Never clip a cutter.
        boxes = np.array([box for _, box in positive])
        if np.any(boxes[:, 0].max(axis=0) > boxes[:, 1].min(axis=0) + 1e-14):
            continue
        positive = " ".join(s for s, _ in positive)
        holes = "".join(f" {op} {{ {s} }}" for op, (s, _) in term if op != "within")
        emitted = True
        yield f"e({label}) {{ fill {{ {include} {{ {positive} }}{holes} }} }}"
    if not emitted:
        raise ValueError(f"{instance}/{body.name} has no overlapping GEM solids")


def owner_map(bodies, groups, origin, grids=(), *, pa_bounds=None, occupied=None):
    """PA-local bounds constrain ownership of a labelled node, never prove contact."""
    rows = []
    for instance, e, *_ in bodies:
        key = instance, e.body.name
        box = pa_bounds.get(key) if pa_bounds else None
        if box is None:
            box = np.asarray(e.body.bounds_m)-origin
        for group in e.terminals:
            rows.append([groups[instance, group], *key, "electrode", *box.tolist()])
            if occupied and key in occupied:
                rows[-1].append(occupied[key])
    rows.extend([groups[g.plane.instance, g.group], *g.plane.key, "wall",
                 *(np.asarray(g.bounds_m)-origin).tolist()] for g in grids)
    return "; msdesign owners " + json.dumps(rows, allow_nan=False, separators=(",", ":")) + "\n"


def native_gem(geometry, *, pitch_m, extent_m, origin_m=(0., 0., 0.), surface, deflection_m=None,
               ideal_grids=None, mirror_x=False):
    """Translate solids independently of instrument and voltage waveform.

    With X mirroring supply only the positive half. Each ID includes its reflected image.
    """
    extent = vector(extent_m, 3)
    origin = np.asarray(vector(origin_m, 3))
    lines = [_grid(extent, pitch_m, surface, mirror_x=mirror_x)]
    if ideal_grids is None:
        lines.insert(0, _GEOMETRY_ONLY_PREFIX+"undeclared grid boundaries")
    elif grid_members(ideal_grids):
        raise ValueError("Ideal grids require single-layer project_grid without fractional surfaces")
    bodies = members(geometry)
    if any(len(e.terminals) > 1 for _, e in bodies):
        raise ValueError("Graded electrodes require project_grid with explicit nodal resolution")
    groups = group_numbers(bodies)
    frame = Placement(translation_m=-origin)
    for instance, electrode in bodies:
        label = groups[instance, electrode.group]
        lines.extend(_native_member(instance, electrode, label, frame, extent, deflection_m, surface))
    gem = "\n".join(lines)+"\n"+owner_map(bodies, groups, origin)
    domain = Extent(origin, origin+extent)
    problem = None if ideal_grids is None else grid_problem(geometry, domain, ideal_grids=())
    if mirror_x and problem is not None:
        problem = definition_signature((problem, "mirror_x"))
    return GemProjection(gem, groups, (), problem, tuple(origin), surface, mirror_x=mirror_x)


@dataclass(frozen=True)
class GemProjection:
    """Installed analytic or mesh geometry with one field and contact identity."""
    gem: str
    groups: Mapping[Channel, int]
    files: tuple
    problem: str | None = None
    origin_m: tuple | None = None
    surface: str | None = None
    local: bool = False
    mirror_x: bool = False

    def require_field_support(self, *, watch=file_stamp):
        if self.local:
            raise ValueError("A cropped mesh is for collision only")
        if self.gem.startswith(_GEOMETRY_ONLY_PREFIX):
            raise ValueError(self.gem.splitlines()[0])
        self.check_files(watch)

    def check_files(self, watch):
        for path, state in self.files:
            if tuple(watch(path) or ()) != state:
                raise ValueError(f"STL changed after projection: {path}")


def grid_problem(geometry, domain, *, ideal_grids):
    # GEM accepts origin and span. Form the same upper corner for endpoint callers.
    origin = np.asarray(domain.low_m)
    installed = Extent(origin, origin + (domain.high_m - origin))
    return definition_signature((geometry, grid_members(ideal_grids), installed))


def stl_gem(geometry, directory, *, pitch_m, extent_m, origin_m, surface,
            deflection_m, angle_rad, ideal_grids, identify, mesh_keys=None, window=None, portable=False):
    """Use a verified placed STL package directly. No second placement or resampling."""
    if ideal_grids is None or grid_members(ideal_grids):
        raise ValueError("STL cannot replace ideal grids, specify ideal_grids=() if absent")
    root = Path(directory).resolve(strict=True) if portable else _absolute(directory)
    index = json.loads((root/"geometry.json").read_text(encoding="utf-8"))
    bodies = members(geometry)
    if any(len(e.terminals) > 1 for _, e in bodies):
        raise ValueError("Graded electrodes require project_grid with explicit nodal resolution")
    groups = group_numbers(bodies)
    if (index["unit"] != "mm" or index["coordinates"] != "as_placed"
            or index["scope"] != "solid_electrodes_only" or index["model"] != geometry.name
            or not 0 < real64(index["deflection_m"]) <= real64(deflection_m)
            or not 0 < real64(index["angle_rad"]) <= real64(angle_rad) < np.pi):
        raise ValueError("STL coordinates or accuracy mismatch")
    extent = vector(extent_m, 3)
    domain = Extent(origin_m, np.add(origin_m, extent))
    if window is not None:
        if not domain.encloses(window) or surface != "none":
            raise ValueError("A mesh collision window must lie within the field domain and use nodal surfaces")
        origin_m = window.low_m
        extent = np.subtract(window.high_m, origin_m)
        steps = extent/pitch_m
        if np.any(steps < 2) or not np.allclose(steps, np.rint(steps), atol=1e-10, rtol=0.):
            raise ValueError("Local PA boundary must align with grid")
    frame = Placement(translation_m=-np.array(vector(origin_m, 3)))
    lines = [_grid(extent, pitch_m, surface)]
    files, pa_bounds = [], {}
    # An explicit subset allows a complex part to share a PA with analytical electrodes.
    keys = geometry.groups.keys() if mesh_keys is None else set(mesh_keys)
    if not keys or keys - geometry.groups.keys() or len(keys) != len(index["members"]):
        raise ValueError("STL set differs from requested solids")
    for instance, e in bodies:
        if (instance, e.body.name) not in keys:
            label = groups[instance, e.group]
            lines.extend(_native_member(instance, e, label, frame, extent, deflection_m, surface,
                                        crop=window is not None))
            continue
        i = len(files)+1
        row = index["members"][i-1]
        if (row["instance"], row["body"], row["group"], row["number"], row["file"], row["definition"]) != (
                instance, e.body.name, e.group, i, f"electrode-{i}.stl", definition_signature(e.body)):
            raise ValueError("STL body, placement or group mismatch")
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
        if (np.any(low >= high) or (window is None and
                (np.any(low < -1e-14) or np.any(high > np.array(extent)+1e-14)))):
            raise ValueError(f"STL {instance}/{e.body.name} outside domain")
        reference = path.name if portable else path.as_posix()
        part = _placed(f'stl("{reference}")', frame)
        lines.append(f'e({groups[instance, e.group]}) {{ {part} }} ; {row["sha256"]}')
    owners = owner_map(bodies, groups, origin_m, pa_bounds=pa_bounds)
    return GemProjection("\n".join(lines)+"\n"+owners, groups, tuple(files),
                         grid_problem(geometry, domain, ideal_grids=()), tuple(frame.translation_m * -1),
                         surface, window is not None)


def plate_gem(*, pitch_m, width_m, gap_m, backing_m, transparent_internal=False,
              groups=(("plates", "lower"), ("plates", "upper"))):
    """Ordered parallel electrodes along z with solid backing only at the last plane."""
    width, backing = vector((width_m, backing_m), 2)
    gap = array64(gap_m)
    keys = tuple(map(channel_key, groups))
    if min(width, backing) <= 0 or not 2 <= len(keys) <= 127 or len(set(keys)) != len(keys):
        raise ValueError("Specify positive plate dimensions and 2 to 127 ordered independent groups")
    if gap.ndim == 0:
        gap = np.repeat(gap, len(keys)-1)
    if gap.shape != (len(keys)-1,) or np.any(gap <= 0):
        raise ValueError("Require one positive gap per electrode interval")
    edges = np.r_[0., np.cumsum(gap)]
    end = edges[-1]+backing
    lines = [_grid((width, width, end), pitch_m)]
    transparent = boolean(transparent_internal)
    if transparent:
        dx, dy, dz = np.broadcast_to(np.asarray(pitch_m, dtype=float), (3,))
        nodes = np.r_[width/dx, width/dy, edges/dz]
        if (len(keys) < 3 or min(nodes[:2]) < 2 or np.any(np.diff(np.rint(nodes[2:])) < 1)
                or np.any(np.abs(nodes-np.rint(nodes)) > 1e-9)):
            raise ValueError("Transparent reference plates require aligned internal planes")
    owners = []
    for i, key in enumerate(keys, 1):
        a = float(edges[i-1])
        b = end if i == len(keys) else a
        box = _mm((0, 0, a, width, width, b))
        lines.append(f"e({i}) {{ fill {{ within {{ box3d({box}) }} }} }}")
        kind = "transparent" if transparent and 1 < i < len(keys) else "electrode"
        owners.append([i, *key, kind, [0,0,a], [width,width,float(b)]])
    lines.append("; msdesign owners " + json.dumps(owners))
    return "\n".join(lines)+"\n", MappingProxyType({key: i for i, key in enumerate(keys, 1)})
