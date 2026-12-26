"""Rasterize placed electrodes on a Cartesian lattice, with optional drive bindings."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from operator import index

import numpy as np

from ...fields.wiring import DriveTable
from ...geometry.curves import polyline_m
from ...geometry.electrodes import grid_members, members
from ...geometry.extent import Extent
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Extrude, bore, bounds_m, half_widths, inside, local_xyz, primitives, through_cut
from ...physics.quantities import Channel, immutable, real64, vector
from .geometry import GemProjection, _ceil_grid, _grid, _native_member, grid_problem, group_numbers, owner_map
from .inputs import _BATCH_ARGS, _GEOMETRY_ONLY_PREFIX, _absolute, _number, _write


@dataclass(frozen=True)
class GridProjection:
    gem: str
    origin_m: tuple
    pitch_m: tuple
    nodes: np.ndarray
    groups: Mapping[Channel, int]
    node_counts: dict
    open_bores: dict
    drives: DriveTable | None
    grid_counts: dict
    ideal_groups: tuple
    unsupported_groups: tuple
    problem: str
    local: bool
    surface: str

    def require_field_support(self):
        """Reject field or flight preparation when active electrical groups are absent."""
        if self.drives is None:
            raise ValueError("geometry-only projection has no drive bindings")
        if self.unsupported_groups:
            missing = ", ".join(f"{instance}/{group}" for instance, group in self.unsupported_groups)
            raise ValueError(f"SIMION has no electrical boundary for: {missing}")


def _node_boxes(nodes):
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
                    yield group, box
            x_lo = x_hi + 1


def _node_gem(nodes, pitch_m):
    """Encode exactly the selected nodes as rectangular GEM fills."""
    dx = ",".join(_number(v*1000) for v in pitch_m)
    if len(set(pitch_m)) == 1:
        dx = _number(pitch_m[0]*1000)
    lines = [f"pa_define({','.join(map(str, nodes.shape))},planar,none,electrostatic,,"
             f"{dx},unit=gu,surface=none)"]
    for group, box in _node_boxes(nodes):
        args = ",".join(map(str, box))
        lines.append(f"e({group}) {{ fill {{ within {{ box3d({args}) }} }} }}")
    return "\n".join(lines)+"\n"


def _extend_boxes(runs, mask, offset):
    """Reuse the actual fill decomposition, merging slabs split only for memory."""
    for _, box in _node_boxes(mask):
        x, y, z, u, v, w = map(int, np.add(box, (*offset, *offset)))
        spans = runs.setdefault((x, y, u, v), [])
        if spans and spans[-1][1]+1 == z:
            spans[-1][1] = w
        else:
            spans.append([z, w])


def _place_grid(nodes, boundary, label, origin, step):
    plane = boundary.plane
    axis = int(np.argmax(np.abs(plane.normal)))
    row = (plane.center_m[axis]-origin[axis])/step[axis]
    if (np.max(np.abs(np.delete(plane.normal, axis))) > 1e-12
            or abs(row-round(row)) > 1e-9):
        raise ValueError(f"{plane.key} ideal grid must align with a single grid layer")
    low, high = (np.rint((point-origin)/step).astype(int) for point in boundary.bounds_m)
    if low[axis] != high[axis]:
        raise ValueError(f"{plane.key} ideal grid exceeds one layer")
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
        raise ValueError(f"{plane.key} ideal grid lacks free nodes or overlaps boundaries")
    for direction in (-1, 1):
        next_row = list(window)
        j = round(row)+direction
        next_row[axis] = slice(j, j+1)
        if nodes[tuple(next_row)][interior].any():
            raise ValueError(f"{plane.key} adjacent aperture layers occupied")
    area[mask] = label
    return int(interior.sum())


def _passage(shape, sections):
    """A coaxial bore or a single through-slot across the stock on its own axis."""
    if hole := bore(shape):
        return np.array([[0., 0., 0.], [0., 0., hole.length_m]])
    if not isinstance(shape, Boolean) or len(shape.tools) != 1:
        return None
    cut = through_cut(shape, shape.tools[0])
    if cut is None:
        return None
    pose = cut.placement
    r = pose.rotation.T
    low, high = bounds_m(shape.base, Placement(r, -r @ pose.translation_m))
    half = np.array(half_widths(cut.shape))
    if np.any(low[:2] >= -half) or np.any(high[:2] <= half):
        return None
    ends = pose.position([[0., 0., low[2]], [0., 0., high[2]]])
    # A cutter inside a concave envelope can miss the actual stock entirely.
    return ends if inside(shape.base, *ends.mean(axis=0), sections=sections) else None


def project_grid(geometry, *, drives=None, ideal_grids=None, required_bores=(), pitch_m=.0005, padding_m=.002,
                 max_memory_bytes=None, domain=None, window=None, surface="none", deflection_m=None):
    """Preflight nominal nodes. Fractional surfaces come from physical shapes, never voxel boxes."""
    pitch_m = vector(pitch_m, 3) if np.ndim(pitch_m) else (real64(pitch_m),)*3
    padding_m = real64(padding_m)
    if min(pitch_m) <= 0 or max(pitch_m) > padding_m:
        raise ValueError("the PA needs a positive pitch and at least one node of padding")
    bodies = []
    sections = {}
    for name, electrode in members(geometry):
        try:
            shape = electrode.body.shape
            for part in primitives(shape):
                if isinstance(part, Extrude) and part.profile not in sections:
                    if deflection_m is None:
                        raise ValueError("Extruded profiles require explicit deflection_m")
                    points = polyline_m(part.profile, deflection_m=deflection_m)[:-1]
                    if len(points) < 3 or np.any(np.all(points == np.roll(points, 1, axis=0), axis=1)):
                        raise ValueError("Degenerate extrusion contour, reduce deflection_m")
                    sections[part.profile] = points
            inside(shape, 0., 0., 0., sections=sections)  # Fail before allocating a PA.
            bodies.append((name, electrode, *electrode.body.bounds_m))
        except ValueError as error:
            raise ValueError(f"Cannot discretize {name}/{electrode.body.name} on SIMION grid, {error}") from error
    grids = grid_members(() if ideal_grids is None else ideal_grids)
    if surface not in ("none", "fractional") or grids and surface != "none":
        raise ValueError("Specify none or fractional, ideal grids require none")
    if deflection_m is not None and (surface != "fractional" and not sections or real64(deflection_m) <= 0):
        raise ValueError("Specify positive deflection for curved GEM or extruded profiles only")
    groups = group_numbers(bodies, grids)
    unsupported = ()
    if drives is not None:
        if type(drives) is not DriveTable or not groups.keys() <= drives.groups:
            raise ValueError("Specify voltage for every electrode")
        unsupported = tuple(k for k in drives.groups if k not in groups)
        if ideal_grids is None and not unsupported:
            raise ValueError("Declare ideal grids explicitly, use ideal_grids=() if absent")
    ideal_groups = tuple(dict.fromkeys((g.plane.instance, g.group) for g in grids))

    boxes = [(lo, hi) for _, _, lo, hi in bodies] + [g.bounds_m for g in grids]
    low, high = np.min(boxes, axis=0)[0], np.max(boxes, axis=0)[1]
    if window is not None:
        if (domain is None or not domain.encloses(window) or grids
                or np.any(low <= domain.low_m) or np.any(high >= domain.high_m)):
            raise ValueError("Local PA requires complete joint boundary and solid electrodes")
        origin = window.low_m
        steps = np.subtract(window.high_m, origin)/pitch_m
        if np.any(steps < 2) or not np.allclose(steps, np.rint(steps), atol=1e-10, rtol=0.):
            raise ValueError("Local PA boundary must align with grid")
        shape = tuple(int(round(n))+1 for n in steps)
    elif domain is None:
        origin = tuple(-_ceil_grid((padding_m-float(lo))/h)*h for lo,h in zip(low, pitch_m))
        shape = tuple(_ceil_grid((float(hi)+padding_m-lo)/h)+1
                      for hi, lo, h in zip(high, origin, pitch_m, strict=True))
        domain = Extent(origin, np.add(origin, np.multiply(np.subtract(shape, 1), pitch_m)))
    else:
        origin = domain.low_m
        steps = (np.subtract(domain.high_m, origin)/pitch_m)
        if (not np.allclose(steps, np.rint(steps), atol=1e-10, rtol=0.)
                or np.any(low < np.add(origin, pitch_m)) or np.any(high > np.subtract(domain.high_m, pitch_m))):
            raise ValueError("Joint boundary must align and enclose electrodes with one exterior layer")
        shape = tuple(int(round(n))+1 for n in steps)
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
    occupied, profiles = {}, []
    for name, electrode, low, high in bodies:
        body = electrode.body
        key = name, body.name
        label = groups[name, electrode.terminals[0]]
        graded = len(electrode.terminals) == 2
        if graded:
            if surface != "none" or window is not None:
                raise ValueError("Graded boundaries require a complete nodal field")
            if any((k in ideal_groups or sum(n == name and k[1] in e.terminals
                                            for n, e, *_ in bodies) != 1)
                   for k in ((name, t) for t in electrode.terminals)):
                raise ValueError("Use distinct terminal groups and share supplies through wiring")
            other_label = groups[name, electrode.group.back]
            axis, offset = electrode.group.depth(body)
            step = axis * pitch_m
            base = float(offset + axis @ origin)
            refs = {}
        # Only same-number solids whose bounding boxes overlap need the finer attribution.
        shared = surface == "none" and any(
            other == name and obj is not electrode and obj.group == electrode.group
            and np.all(lo <= high+tol) and np.all(hi >= low-tol)
            for other, obj, lo, hi in bodies)
        runs = {}
        lower = np.ceil((low-origin-tol)/pitch_m).astype(int)
        upper = np.floor((high-origin+tol)/pitch_m).astype(int)
        if window is not None:
            lower = np.maximum(0, lower)
            upper = np.minimum(np.subtract(shape, 1), upper)
            if np.any(lower > upper):
                continue
        cells = 0
        # Slice the 3-D grid to bound scratch memory for slanted solids.
        for start in range(lower[2], upper[2]+1, 16):
            slices = (slice(lower[0], upper[0]+1), slice(lower[1], upper[1]+1),
                      slice(start, min(start+16, upper[2]+1)))
            target = nodes[slices]
            axes = (a*h+o for a, h, o in zip(np.ogrid[slices], pitch_m, origin, strict=True))
            xyz = local_xyz(body.placement, *axes)
            mask = np.broadcast_to(inside(body.shape, *xyz, tolerance_m=tol, sections=sections), target.shape)
            if np.any((target[mask] != 0) & (target[mask] != label)):
                raise ValueError(f"{name}/{body.name} shares nodes with another voltage group")
            cells += np.count_nonzero(mask)
            if shared:
                _extend_boxes(runs, mask, (lower[0], lower[1], start))
            if graded and mask.any():
                depth = (base + sum(h*a for h, a in zip(step, np.ogrid[slices])))[mask]
                # Fast Adjust takes the first node in PA order for each ID as its
                # reference on reopen. Only pure terminal weights can anchor an ID.
                if not refs:
                    first = np.unravel_index(mask.T.argmax(), mask.T.shape)[::-1]
                    point = np.add(first, (lower[0], lower[1], start))
                    anchor = base + step @ point
                    if min(abs(anchor), abs(anchor-1)) > 1e-9:
                        raise ValueError("Align the first graded PA node with a terminal")
                    front_first = anchor < .5
                front = depth < 1-1e-9 if front_first else depth <= 1e-9
                target[mask] = np.where(front, label, other_label)
                for tag, end in ((label, 0.), (other_label, 1.)):
                    if tag not in refs and np.any(abs(depth-end) <= 1e-9):
                        local = np.unravel_index((target == tag).T.argmax(), target.T.shape)[::-1]
                        refs[tag] = np.add(local, (lower[0], lower[1], start)).tolist()
            else:
                target[mask] = label
        if graded:
            if len(refs) != 2:
                raise ValueError("Grid misses a graded terminal, align the end faces or refine")
            profiles.append([label, other_label, step.tolist(), base, electrode.group.fractions,
                             lower.tolist(), upper.tolist(), refs[label], refs[other_label]])
        if runs:
            occupied[key] = [[x, y, z, u, v, w] for (x, y, u, v), spans in runs.items() for z, w in spans]
        if not cells:
            raise ValueError(f"{name}/{body.name} disappears on the requested grid")
        node_counts[key] = cells
        ends = _passage(body.shape, sections)
        if ends is not None:
            axis = (body.placement.position(ends)-origin)/pitch_m
            ijk = np.rint(axis).astype(int)
            if np.any(ijk < 0) or np.any(ijk >= shape):
                continue
            count = 1 + np.max(np.abs(ijk[1]-ijk[0]))
            line = np.rint(np.linspace(*axis, count)).astype(int)
            # A separate plug can be deliberate. The cut itself must survive rasterization.
            if nodes[tuple(line.T)].any():
                xyz = local_xyz(body.placement, *(origin+line*pitch_m).T)
                if np.any(inside(body.shape, *xyz, tolerance_m=tol, sections=sections)):
                    raise ValueError(f"Grid blocks through-bore axis {key}, realign or refine")
            bore_lines[key] = line
    open_bores = {key: int(np.count_nonzero(nodes[tuple(line.T)] == 0))
                  for key, line in bore_lines.items()}
    for key in required_bores:
        if key not in bore_lines or open_bores[key] != len(bore_lines[key]):
            raise ValueError(f"unverified or blocked through-bore {key}")

    grid_counts = {g.plane.key: _place_grid(nodes, g, groups[g.plane.instance, g.group], origin, pitch_m)
                   for g in grids}
    if window is not None and drives is not None:
        present = {groups[name, e.group] for name, e, *_ in bodies if (name, e.body.name) in node_counts}
        missing = [key for key, i in groups.items() if i not in present]
        if missing:
            raise ValueError(f"Missing local PA reference nodes for {missing}, enlarge domain or solve globally")
    if surface == "fractional":
        extent = np.multiply(np.subtract(shape, 1), pitch_m)
        lines = [_grid(extent, pitch_m, surface, shape=shape)]
        frame = Placement(translation_m=-origin)
        for name, e, *_ in bodies:
            if (name, e.body.name) in node_counts:
                lines.extend(_native_member(name, e, groups[name, e.group], frame, extent, deflection_m,
                                            surface, crop=window is not None))
        gem = "\n".join(lines)+"\n"
    else:
        gem = _node_gem(nodes, pitch_m)
    if profiles:
        gem += "; msdesign profiles " + json.dumps(profiles, allow_nan=False) + "\n"
    gem += owner_map(bodies, groups, origin, grids, occupied=occupied)
    if not drives:
        gem = f"{_GEOMETRY_ONLY_PREFIX}missing drives\n{gem}"
    elif unsupported:
        missing = ", ".join(f"{instance}/{group}" for instance, group in unsupported)
        gem = f"{_GEOMETRY_ONLY_PREFIX}{missing}\n{gem}"
    return GridProjection(gem, tuple(map(float, origin)), pitch_m, immutable(nodes),
                          groups, node_counts, open_bores, drives,
                          grid_counts, ideal_groups, unsupported, grid_problem(geometry, domain, ideal_grids=grids),
                          window is not None, surface)


def array_spec(projection):
    """Only decode the two pa_define layouts emitted by this adapter."""
    if isinstance(projection, GridProjection):
        return projection.gem, projection.groups, projection.nodes.shape, projection.pitch_m
    if isinstance(projection, GemProjection):
        gem, groups = projection.gem, projection.groups
    else:
        gem, groups = projection
    fields = gem.split("pa_define(", 1)[1].split(")", 1)[0].split(",")
    shape = tuple(map(int, fields[:3]))
    pitch = tuple(float(v)*1e-3 for v in fields[7:10])
    return gem, groups, shape, pitch


def verify_geometry(path, projection):
    """Stream a newly converted PA#. Return counts by electrode group, excluding free nodes."""
    from .inputs import pa_header

    _, groups, shape, pitch_m = array_spec(projection)
    if set(groups.values()) != set(range(1, len(groups)+1)):
        raise ValueError("Potential groups do not match GEM IDs")
    counts = np.zeros(len(groups)+1, dtype=np.int64)
    with path.open("rb") as stream:
        sym, maximum, nx, ny, nz, flags, pitch = pa_header(stream)
        if ((sym,nx,ny,nz)!=(1,*shape) or flags & 7 != getattr(projection, "mirror_x", False)
                or not 0 < maximum < np.inf):
            raise ValueError("Grid dimensions or mirror flags differ from requested assembly")
        np.testing.assert_allclose(pitch,np.multiply(pitch_m, 1000),rtol=0,atol=1e-12)
        for z in range(nz):
            data = np.frombuffer(stream.read(nx*ny*8),dtype="<f8").reshape(ny,nx)
            if isinstance(projection, GridProjection) and projection.surface == "none":
                expected = projection.nodes[:,:,z].T
                np.testing.assert_array_equal(data,np.where(expected,expected+2*maximum,0.))
            labels = data[data != 0] - 2*maximum
            if not np.all((labels >= 1) & (labels < len(counts)) & (labels == np.floor(labels))):
                raise ValueError(f"Unmapped electrode or nonzero free node at PA layer {z}")
            counts += np.bincount(labels.astype(int), minlength=len(counts))
        if stream.read(1):
            raise ValueError("Unmapped extra PA nodes")
    result = {key: int(counts[i]) for key, i in groups.items()}
    if not any(result.values()):
        raise ValueError("No electrode material in native grid")
    for key, n in result.items():
        if not n and not (isinstance(projection, GemProjection) and projection.local
                          or isinstance(projection, GridProjection) and projection.local and not projection.drives):
            raise ValueError(f"Missing potential group {key} in native grid")
    return result


def profiles(gem):
    """The numbered GEM only identifies terminals. Refine also needs the spatial weights."""
    marker = "; msdesign profiles "
    return json.loads(gem.split(marker, 1)[1].splitlines()[0]) if marker in gem else ()


def owners(gem):
    marker = "; msdesign owners "
    tail = gem.rstrip().rsplit("\n", 1)[-1]
    return json.loads(tail[len(marker):]) if tail.startswith(marker) else []


def collision_request(inputs, geometry, domain, *, pitch_m, ideal_grids, executable, window=None,
                      max_memory_bytes=None, deflection_m=None):
    """Prepare a labelled, non-refinable occupancy array without transparent grids."""
    projection = project_grid(geometry, domain=domain, window=window, pitch_m=pitch_m,
                              ideal_grids=(), max_memory_bytes=max_memory_bytes, deflection_m=deflection_m)
    if not projection.node_counts:
        raise ValueError("Contact region covers no material")
    meta = dict(problem=grid_problem(geometry, domain, ideal_grids=ideal_grids),
                origin_m=projection.origin_m, pitch_m=projection.pitch_m, shape=projection.nodes.shape,
                local=projection.local, owners=owners(projection.gem))
    if deflection_m is not None:
        meta["deflection_m"] = real64(deflection_m)
    return _convert(inputs, projection, executable, meta)


def mesh_collision_request(inputs, projection, *, executable):
    """Convert the same installed mesh and analytic bodies without field refinement."""
    if not isinstance(projection, GemProjection) or not projection.files or not projection.problem or projection.surface != "none":
        raise ValueError("Require a bound mesh projection with nodal collision geometry")
    gem, _, shape, pitch = array_spec(projection)
    meta = dict(problem=projection.problem, origin_m=projection.origin_m, pitch_m=pitch, shape=shape,
                local=projection.local, owners=owners(gem))
    return _convert(inputs, projection, executable, meta)


def geometry_request(inputs, projection, *, executable, cores=1):
    """Convert generated GEM without Refine or Fly. Validate before publication."""
    return _convert(inputs, projection, executable, None, cores)


def array_growth(shape, count, gem, fractional):
    from ...invocations.operation import Growth
    size = 56 + 8*prod(map(int, shape))
    parts = [Growth("PA arrays", count*size), Growth("GEM", len(gem)),
             Growth("Scripts, metadata and PA0 trailer", len(gem)+(64 << 10), "estimated")]
    if fractional:
        # Sidecars depend on surface intersections. One PA is a planning proxy, not a bound.
        parts.append(Growth("Fractional surface", size, "estimated"))
    return tuple(parts)


def _convert(inputs, projection, executable, collision, cores=1):
    from hashlib import sha256
    from ...invocations.operation import Operation
    from ..desktop import BoundFiles, EXCLUSIVE_PROCESSES
    from .evidence import observe, pa_files

    binary = _absolute(executable)
    bound = BoundFiles(inputs.identify)
    if isinstance(projection, GemProjection):
        projection.check_files(bound.watch)
    elif isinstance(projection, tuple):
        projection = projection[0], dict(projection[1])
    gem, _, shape, _ = array_spec(projection)
    if collision:
        gem = gem.replace(",electrostatic,", ",electric_,", 1)
    key = sha256((bound.identify(binary)+gem+json.dumps((collision, cores))).encode("ascii")).hexdigest()

    def prepare(work):
        bound.check()
        path = work/"geometry.gem"
        _write(path,gem)
        return [binary, *_BATCH_ARGS, f"--num-threads={cores}", "gem2pa", path, work/"geometry.pa#"]

    def collect(work):
        verify_geometry(work/"geometry.pa#", projection)
        names = ("geometry.gem", "geometry.pa#")
        if collision:
            _write(work/"geometry.json", json.dumps(collision, allow_nan=False))
            names += ("geometry.json",)
        return pa_files(work, "geometry", names)

    return Operation(method="simion.gem2pa.v1", kind="prepare", key=key, prepare=prepare,
                     observe=lambda work, code: observe(work, code, action="gem2pa"),
                     collect=collect, exclusive=EXCLUSIVE_PROCESSES, check_inputs=bound.check,
                     cores=cores, inputs=bound.identities, scale=key,
                     growth=array_growth(shape, 1, gem, getattr(projection, "surface", None) == "fractional"))
