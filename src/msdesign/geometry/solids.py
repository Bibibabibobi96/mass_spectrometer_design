"""Local SI solids. Base centres lie at z=0. Only explicit placements change frames."""
from dataclasses import dataclass, field, replace
from typing import Literal, get_args

import numpy as np

from ..physics.quantities import boolean, real64, vector
from .curves import Arc, BSplineCurve, Helix, Line, Path, Polynomial, bezier_spans, polyline_m
from .placement import Placement


Operation = Literal["difference", "union", "intersection"]


def _positive(owner, *names):
    for name in names:
        value = real64(getattr(owner, name))
        if value <= 0:
            raise ValueError("Shape dimensions must be positive")
        object.__setattr__(owner, name, value)


@dataclass(frozen=True)
class Box:
    width_m: float
    depth_m: float
    length_m: float

    def __post_init__(self):
        _positive(self, "width_m", "depth_m", "length_m")


@dataclass(frozen=True)
class Cylinder:
    radius_m: float
    length_m: float

    def __post_init__(self):
        _positive(self, "radius_m", "length_m")


@dataclass(frozen=True)
class EllipticCylinder:
    x_radius_m: float
    y_radius_m: float
    length_m: float

    def __post_init__(self):
        _positive(self, "x_radius_m", "y_radius_m", "length_m")


@dataclass(frozen=True)
class Frustum:
    bottom_m: float
    top_m: float
    length_m: float

    def __post_init__(self):
        _positive(self, "bottom_m", "top_m", "length_m")
        if self.bottom_m == self.top_m:
            raise ValueError("Use cylinder for equal radii")


@dataclass(frozen=True)
class ConvexPolyhedron:
    """Finite convex solid from extreme vertices. Never hull a concave design."""
    vertices_m: tuple
    planes: tuple = field(init=False, repr=False, compare=False)
    triangles: tuple = field(init=False, repr=False, compare=False)
    volume_m3: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        from scipy.spatial import ConvexHull, QhullError

        points = tuple(vector(v, 3) for v in self.vertices_m)
        if len(points) < 4:
            raise ValueError("Convex polyhedron needs four vertices")
        try:
            hull = ConvexHull(points)
        except QhullError as error:
            raise ValueError("Vertices must span 3D volume") from error
        if len(hull.vertices) != len(points):
            raise ValueError("Expected distinct hull vertices only")
        object.__setattr__(self, "vertices_m", points)
        object.__setattr__(self, "planes", tuple(map(tuple, hull.equations.tolist())))
        object.__setattr__(self, "triangles", tuple(map(tuple, hull.simplices.tolist())))
        object.__setattr__(self, "volume_m3", hull.volume)


@dataclass(frozen=True)
class Extrude:
    profile: Path
    length_m: float

    def __post_init__(self):
        _positive(self, "length_m")
        if type(self.profile) is not Path:
            raise TypeError("Extrusion requires Path profile")
        self.profile.require_loop()

    def convex_prism(self, *, deflection_m):
        """Explicit chord model for contact. Never fill concavities with a convex hull."""
        from scipy.spatial import ConvexHull

        p = polyline_m(self.profile, deflection_m=deflection_m)[:-1]
        if len(p) < 3:
            raise ValueError("Insufficient section vertices")
        contour = ConvexHull(p).vertices
        if len(contour) != len(p) or not any(np.all(np.diff(contour) % len(p) == step)
                                             for step in (1, len(p)-1)):
            raise ValueError("Require a strictly convex, ordered section")
        return ConvexPolyhedron(tuple((x, y, z) for z in (0., self.length_m) for x, y in p))


@dataclass(frozen=True)
class Revolve:
    profile: Path  # (radius, z), full turn about local z

    def __post_init__(self):
        if type(self.profile) is not Path:
            raise TypeError("Revolution requires Path profile")
        self.profile.require_loop()

    @property
    def ring(self):
        """Return the common generating circle only for an ordinary ring torus."""
        arcs = self.profile.segments
        first = arcs[0]
        if (isinstance(first, Arc) and first.center_m[0] > first.radius_m
                and all(isinstance(p, Arc) and p.center_m == first.center_m
                        and p.radius_m == first.radius_m and p.sweep_rad*first.sweep_rad > 0
                        for p in arcs)
                and abs(abs(sum(p.sweep_rad for p in arcs))-2*np.pi) <= 1e-14):
            return first.center_m[0], first.center_m[1], first.radius_m
        return None


@dataclass(frozen=True)
class Sweep:
    path: Path
    radius_m: float  # circular section normal to the tangent

    def __post_init__(self):
        _positive(self, "radius_m")
        if type(self.path) is not Path:
            raise TypeError("Sweep requires Path centerline")
        first = self.path.segments[0]
        if len(first.position_m(first.parameter_range[0])) != 3:
            raise ValueError("Sweep centerline must be 3D")


@dataclass(frozen=True)
class ExactSolid:
    """Immutable external part, in its declared local frame. No file I/O here."""
    source_id: str
    version: str
    member: str

    def __post_init__(self):
        for value in (self.source_id, self.version, self.member):
            if type(value) is not str or not value.strip():
                raise ValueError("Exact external body needs source, version and member")


@dataclass(frozen=True)
class SolidMeasure:
    """Independent measurements in the installed frame. Unknown faces give no edge guarantee."""
    bounds_m: tuple
    volume_m3: float
    straight_generators: bool = False

    def __post_init__(self):
        lo, hi = (vector(row, 3) for row in self.bounds_m)
        if any(a >= b for a, b in zip(lo, hi)):
            raise ValueError("Bounds require positive extent on three axes")
        object.__setattr__(self, "bounds_m", (lo, hi))
        _positive(self, "volume_m3")
        object.__setattr__(self, "straight_generators", boolean(self.straight_generators))


@dataclass(frozen=True)
class Moved:
    shape: "Solid"
    placement: Placement

    def __post_init__(self):
        require_solid(self.shape)
        if type(self.placement) is not Placement:
            raise TypeError("Expected rigid transformation")


@dataclass(frozen=True)
class Boolean:
    operation: Operation
    base: "Solid"
    tools: tuple["Solid", ...]

    def __post_init__(self):
        object.__setattr__(self, "tools", tuple(self.tools))
        if type(self.operation) is not str or self.operation not in get_args(Operation) or not self.tools:
            raise ValueError("Boolean requires operation and nonempty tools")
        for shape in (self.base, *self.tools):
            require_solid(shape)


Solid = ConvexPolyhedron | Box | Cylinder | EllipticCylinder | Frustum | Extrude | Revolve | Sweep | ExactSolid | Moved | Boolean


def require_solid(shape):
    if type(shape) not in Solid.__args__:
        raise TypeError("Expected common solid definition")


def primitives(shape):
    """Leaf shapes, including placed operands and Boolean tools."""
    if isinstance(shape, Moved):
        yield from primitives(shape.shape)
    elif isinstance(shape, Boolean):
        for child in (shape.base, *shape.tools):
            yield from primitives(child)
    else:
        yield shape


def external_members(shape):
    return (s for s in primitives(shape) if isinstance(s, ExactSolid))


def half_widths(shape):
    if isinstance(shape, Box):
        return shape.width_m / 2, shape.depth_m / 2
    if isinstance(shape, Cylinder):
        return shape.radius_m, shape.radius_m
    if isinstance(shape, EllipticCylinder):
        return shape.x_radius_m, shape.y_radius_m
    raise ValueError(f"No fixed section for {type(shape).__name__}")


def _fits_bore(outer, inner):
    if not (isinstance(outer, (Box, Cylinder, EllipticCylinder))
            and isinstance(inner, (Box, Cylinder, EllipticCylinder))
            and outer.length_m == inner.length_m):
        return False
    if isinstance(outer, Cylinder) and isinstance(inner, Box):
        return np.hypot(*half_widths(inner)) < outer.radius_m
    if type(inner) is type(outer) or isinstance(outer, Box) and isinstance(inner, Cylinder):
        return all(i < o for i, o in zip(half_widths(inner), half_widths(outer)))
    return False


def bored(outer, inner):
    """Through bore sharing the base centre and axis."""
    if not _fits_bore(outer, inner):
        raise ValueError("Bore must be strictly smaller and run full length")
    return Boolean("difference", outer, (inner,))


def bore(shape):
    """Recognize the coaxial through cut, independently of names and grouping."""
    if isinstance(shape, Boolean) and shape.operation == "difference":
        hole = shape.tools[0]
        if _fits_bore(shape.base, hole):
            return hole
    return None


def side_passage(shape):
    """Centre line of an axis-aligned side cut through just one sleeve wall."""
    hole = bore(shape)
    if not (isinstance(hole, (Box, Cylinder)) and isinstance(shape.base, (Box, Cylinder))
            and len(shape.tools) == 2):
        return None
    tool = shape.tools[1]
    if not (isinstance(tool, Moved) and isinstance(tool.shape, (Box, Cylinder))
            and np.count_nonzero(tool.placement.rotation) == 3):
        return None
    lo, hi = bounds_m(tool, Placement())
    if not 0 < lo[2] < hi[2] < hole.length_m:
        return None
    center = (lo+hi)/2

    def wall(s, axis, side):
        if isinstance(s, Cylinder):
            return np.sqrt(s.radius_m**2-side**2)
        return half_widths(s)[axis]

    for i, j in ((0, 1), (1, 0)):
        if isinstance(tool.shape, Cylinder) and not tool.placement.rotation[i, 2]:
            continue
        edge = max(abs(lo[j]), abs(hi[j]))
        if edge >= half_widths(hole)[j]:
            continue
        for sign, start, stop in ((1, lo[i], hi[i]), (-1, -hi[i], -lo[i])):
            if abs(start) < wall(hole, i, edge) and stop > half_widths(shape.base)[i]:
                ends = np.tile(center, (2, 1))
                ends[:, i] = sign*wall(hole, i, center[j]), sign*wall(shape.base, i, center[j])
                return ends
    return None


def through_cut(shape, tool):
    """Extend a proven axial opening for closed-grid occupancy, keeping its side walls."""
    if shape.operation != "difference":
        return None
    cutter, pose = (tool.shape, tool.placement) if isinstance(tool, Moved) else (tool, Placement())
    if tool is not bore(shape):
        if tool is shape.tools[-1] and side_passage(shape) is not None:
            return tool  # Already extends on both sides of the wall.
        base = shape.base
        stock = base.shape if isinstance(base, Moved) else base
        if (len(shape.tools) == 1 and isinstance(base, Cylinder) and isinstance(cutter, (Cylinder, Box))
                and np.array_equal(pose.rotation, np.eye(3)) and pose.translation_m[2] == 0.
                and cutter.length_m == base.length_m):
            xy = abs(pose.translation_m[:2])
            reach = (np.linalg.norm(xy)+cutter.radius_m if isinstance(cutter, Cylinder)
                     else np.linalg.norm(xy+half_widths(cutter)))
            if reach >= base.radius_m:
                return None
            return Moved(replace(cutter, length_m=3*base.length_m),
                         pose.compose(Placement(translation_m=(0., 0., -base.length_m))))
        if len(shape.tools) != 1 or not isinstance(cutter, Box) or not isinstance(stock, (Box, Extrude)):
            return None
        # Test in the cutter frame. A side flush with an outer face may itself be
        # an opening. Do not put a metal cap there or extend a blind recess.
        frame = Placement(pose.rotation.T, -pose.rotation.T @ pose.translation_m)
        if isinstance(base, Moved):
            frame = frame.compose(base.placement)
        low, high = bounds_m(stock, frame)
        eps = 16*np.spacing(np.max(np.abs([low, high])))
        half = np.array(half_widths(cutter))
        if (low[2] < -eps or high[2] > cutter.length_m + eps
                or np.any(abs(low[:2]+half) <= eps) or np.any(abs(high[:2]-half) <= eps)):
            return None
        if isinstance(stock, Extrude):
            # A concave profile may have a flush side port inside its envelope.
            sweep = frame.rotation[:2, 2]*stock.length_m
            for edge in stock.profile.segments:
                if isinstance(edge, Arc):
                    continue
                for span in bezier_spans(edge):
                    xy = np.asarray(span) @ frame.rotation[:2, :2].T + frame.translation_m[:2]
                    lo = xy.min(axis=0) + np.minimum(sweep, 0.)
                    hi = xy.max(axis=0) + np.maximum(sweep, 0.)
                    if np.any(lo > half+eps) or np.any(hi < -half-eps):
                        continue
                    if np.any((hi-lo <= eps) & (abs(abs(lo)-half) <= eps)):
                        return None
    h = cutter.length_m
    return Moved(replace(cutter, length_m=3*h), pose.compose(Placement(translation_m=(0., 0., -h))))


def recess_meridian(shape):
    """Boundary of a concentric blind cut from the +z end, including steps and tapers."""
    if not (isinstance(shape, Boolean) and shape.operation == "difference"
            and isinstance(shape.base, Cylinder)):
        return None
    r, h = shape.base.radius_m, shape.base.length_m
    wall = [(0., 0.), (r, 0.), (r, h)]
    for cut in shape.tools:
        if not isinstance(cut, Moved) or not isinstance(cut.shape, (Cylinder, Frustum)):
            return None
        p, s = cut.placement, cut.shape
        x, y, z = p.translation_m
        a, b = (s.bottom_m, s.top_m) if isinstance(s, Frustum) else (s.radius_m, s.radius_m)
        if (x or y or p.rotation[2, 2] != 1 or max(a, b) >= r or z <= 0
                or abs(z+s.length_m-wall[-1][1]) > 8*np.spacing(h)):
            return None
        if wall[-1][0] != b:
            wall.append((b, wall[-1][1]))
        wall.append((a, z))
    return (*wall, (0., wall[-1][1]))


def straight_meridian(shape):
    """Closed straight-sided profile in (radius, z)."""
    if isinstance(bore(shape), Cylinder) and isinstance(shape.base, Cylinder) and len(shape.tools) == 1:
        a, b, h = shape.tools[0].radius_m, shape.base.radius_m, shape.base.length_m
        return ((a, 0.), (b, 0.), (b, h), (a, h))
    if isinstance(shape, Boolean):
        return recess_meridian(shape)
    if isinstance(shape, Revolve) and all(isinstance(s, Line) and s.start_m[0] >= 0
                                          for s in shape.profile.segments):
        return tuple(s.start_m for s in shape.profile.segments)
    return None


def profile_distance(profile, r, z, *, revolved=True):
    # Project onto each finite edge. A radial ray counts a shared vertex only once.
    distance, inside = np.inf, False
    a, b = profile[-1]
    for c, d in profile:
        if revolved and a == c == 0:  # The rotation axis inside a solid is not a physical surface.
            a, b = c, d
            continue
        dr, dz = c-a, d-b
        u = np.clip(((r-a)*dr+(z-b)*dz)/(dr*dr+dz*dz), 0., 1.)
        distance = np.minimum(distance, np.hypot(r-a-u*dr, z-b-u*dz))
        if dz:
            inside = inside ^ (((z > b) != (z > d)) & (r < a+(z-b)*dr/dz))
        a, b = c, d
    return np.where(inside, -distance, distance)


def bounds_m(shape, pose):
    """World axis-aligned envelope. For booleans this is a conservative box."""
    if isinstance(shape, Moved):
        return bounds_m(shape.shape, pose.compose(shape.placement))
    if isinstance(shape, Boolean):
        base = bounds_m(shape.base, pose)
        if shape.operation == "difference":
            return base
        boxes = np.asarray([base, *(bounds_m(t, pose) for t in shape.tools)])
        if shape.operation == "union":
            return boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
        return boxes[:, 0].max(axis=0), boxes[:, 1].min(axis=0)
    if isinstance(shape, ConvexPolyhedron):
        vertices = pose.position(shape.vertices_m)
        return vertices.min(axis=0), vertices.max(axis=0)
    if isinstance(shape, (Extrude, Revolve)):
        # Conservative convex-hull envelope. Never used as metal or exact cut bounds.
        points = []
        for segment in shape.profile.segments:
            if isinstance(segment, Arc):
                points.extend([np.array(segment.center_m)+k*segment.radius_m for k in (-1, 1)])
            else:
                points.extend(point for span in bezier_spans(segment) for point in span)
        (a, b), (c, d) = np.min(points, axis=0), np.max(points, axis=0)
        if isinstance(shape, Revolve):
            outer = Cylinder(max(abs(a), abs(c)), d-b)
            offset = (0., 0., b)
        else:
            outer = Box(c-a, d-b, shape.length_m)
            offset = ((a+c)/2, (b+d)/2, 0.)
        return bounds_m(outer, pose.compose(Placement(translation_m=offset)))
    if isinstance(shape, Sweep) and len(shape.path.segments) == 1 and isinstance(shape.path.segments[0], Helix):
        wire = shape.path.segments[0]
        ends = pose.position(((0., 0., 0.), (0., 0., wire.pitch_m*wire.turns)))
        half = shape.radius_m + wire.radius_m*np.linalg.norm(pose.rotation[:, :2], axis=1)
        return ends.min(axis=0)-half, ends.max(axis=0)+half
    if isinstance(shape, Sweep) and all(isinstance(part, BSplineCurve) for part in shape.path.segments):
        points = pose.position([p for part in shape.path.segments for p in part.control_points_m])
        return points.min(axis=0)-shape.radius_m, points.max(axis=0)+shape.radius_m
    if not isinstance(shape, (Box, Cylinder, EllipticCylinder, Frustum)):
        raise ValueError(f"Bounds of {type(shape).__name__} require exact kernel")
    u, v, w = pose.rotation.T
    bottom = pose.translation_m
    top = bottom + w * shape.length_m
    if isinstance(shape, Frustum):
        radial = np.hypot(u, v)
        a, b = radial * shape.bottom_m, radial * shape.top_m
    else:
        rx, ry = half_widths(shape)
        a = b = (np.abs(rx*u) + np.abs(ry*v) if isinstance(shape, Box) else np.hypot(rx*u, ry*v))
    return np.minimum(bottom-a, top-b), np.maximum(bottom+a, top+b)


def attained_bounds_m(shape, pose):
    """Return only extrema attained on the solid. Unknown bounds require a kernel measurement."""
    while isinstance(shape, Moved):
        pose, shape = pose.compose(shape.placement), shape.shape
    if isinstance(shape, Boolean) and len(shape.tools) == 1 and bore(shape):
        shape = shape.base
    if isinstance(shape, (Box, Cylinder, EllipticCylinder, Frustum, ConvexPolyhedron)):
        lo, hi = bounds_m(shape, pose)
    elif isinstance(shape, Extrude):
        # Every extremum is on an end contour. Rotate before splitting at stationary points.
        points = []
        axes = pose.rotation[:, :2].T
        for edge in shape.profile.segments:
            if isinstance(edge, Line):
                points.append(edge.start_m @ axes)
                continue
            if isinstance(edge, Polynomial):
                edge = edge.as_bspline()
            if not isinstance(edge, BSplineCurve):
                return None
            curve = replace(edge, control_points_m=edge.control_points_m @ axes)
            for span in bezier_spans(curve, split_extrema=True):
                points.extend((span[0], span[-1]))
        sweep = pose.rotation[:, 2]*shape.length_m
        lo = pose.translation_m+np.min(points, axis=0)+np.minimum(sweep, 0.)
        hi = pose.translation_m+np.max(points, axis=0)+np.maximum(sweep, 0.)
    else:
        return None
    return lo, hi


def local_xyz(pose, x, y, z):
    """Inverse transform of sparse grid axes or single points."""
    values = tuple(q-d for q, d in zip((x, y, z), pose.translation_m))
    return tuple(sum(c*q for c, q in zip(axis, values) if c) for axis in pose.rotation.T)


class KernelRequired(ValueError):
    """The solid has no analytic point membership test."""


def inside(shape, x, y, z, *, tolerance_m=None, error_m=None, sections=None):
    """Strict interior. Projection roundoff is separate from deliberate grid coverage."""
    if isinstance(shape, Moved):
        pose = shape.placement
        if error_m is not None:
            error_m = error_m @ np.abs(pose.rotation) + pose.local_roundoff_m(np.stack((x, y, z), axis=-1))
        return inside(shape.shape, *local_xyz(pose, x, y, z), tolerance_m=tolerance_m, error_m=error_m, sections=sections)
    if isinstance(shape, Boolean):
        if profile := recess_meridian(shape):
            distance = profile_distance(profile, np.hypot(x, y), z)
            err = 0. if error_m is None else np.sum(error_m, axis=-1)
            return distance < -err if tolerance_m is None else distance <= tolerance_m + err
        result = inside(shape.base, x, y, z, tolerance_m=tolerance_m, error_m=error_m, sections=sections)
        for tool in shape.tools:
            if shape.operation == "difference":
                # Preserve the bore wall on the grid, but clear both ends of a flush cut.
                if tolerance_m is not None and (cut := through_cut(shape, tool)):
                    remove = inside(cut, x, y, z, tolerance_m=-tolerance_m, error_m=error_m, sections=sections)
                else:
                    remove = inside(tool, x, y, z, tolerance_m=tolerance_m or 0., error_m=error_m, sections=sections)
                result = result & np.logical_not(remove)
            else:
                other = inside(tool, x, y, z, tolerance_m=tolerance_m, error_m=error_m, sections=sections)
                result = result | other if shape.operation == "union" else result & other
        return result
    ex, ey, ez = (0., 0., 0.) if error_m is None else np.moveaxis(error_m, -1, 0)
    if isinstance(shape, ConvexPolyhedron):
        result = True
        for a, b, c, d in shape.planes:
            depth = a*x + b*y + c*z + d
            err = abs(a)*ex + abs(b)*ey + abs(c)*ez
            result = result & ((depth < -err) if tolerance_m is None else (depth <= tolerance_m+err))
        return result
    tol = 0. if tolerance_m is None else tolerance_m
    if isinstance(shape, Revolve):
        profile = sections.get(shape.profile) if sections is not None else None
        if profile is None:
            profile = straight_meridian(shape)
        if profile is not None:
            offset = profile_distance(profile, np.hypot(x, y), z)
        elif shape.ring is not None:
            major, level, a = shape.ring
            offset = np.hypot(np.hypot(x, y)-major, z-level)-a
        else:
            raise KernelRequired("Queries on Revolve require exact kernel")
        err = ex+ey+ez
        return offset < -err if tolerance_m is None else offset <= tol+err
    if isinstance(shape, Box):
        dx, dy = abs(x)-shape.width_m/2, abs(y)-shape.depth_m/2
        if tolerance_m is None:
            return (dx < -ex) & (dy < -ey) & (z > ez) & (z < shape.length_m-ez)
        return (dx <= tol+ex) & (dy <= tol+ey) & (z >= -tol-ez) & (z <= shape.length_m+tol+ez)
    elif isinstance(shape, Extrude) and sections is not None:
        # Only explicit polygonal approximations can stand in for the design profile.
        radial = profile_distance(sections[shape.profile], x, y, revolved=False)
    elif isinstance(shape, EllipticCylinder):
        radial = (np.hypot(x/shape.x_radius_m, y/shape.y_radius_m)-1)*min(shape.x_radius_m, shape.y_radius_m)
    elif isinstance(shape, (Cylinder, Frustum)):
        radius = (shape.radius_m if isinstance(shape, Cylinder) else
                  shape.bottom_m + (shape.top_m-shape.bottom_m)*z/shape.length_m)
        radial = np.hypot(x, y)-radius
    else:
        raise KernelRequired(f"Queries on {type(shape).__name__} require exact kernel")
    err = ex + ey
    if isinstance(shape, Frustum):
        err = err + abs(shape.top_m-shape.bottom_m)/shape.length_m*ez
    if tolerance_m is None:
        return (radial < -err) & (z > ez) & (z < shape.length_m-ez)
    return (radial <= tol+err) & (z >= -tol-ez) & (z <= shape.length_m+tol+ez)
