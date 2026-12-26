"""Named local bodies and their electrical use. No instrument or software state."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from urllib.parse import quote

import numpy as np

from ..physics.quantities import real64, vector
from .placement import Placement, YZ_TO_X
from .shapes import ObservationPlane, box_faces, cylinder_faces
from .solids import Boolean, Box, Extrude, Moved, Cylinder, EllipticCylinder, Frustum, Solid, bore, bounds_m, inside, require_solid


@dataclass(frozen=True)
class Body:
    geometric_inputs_only = True
    name: str
    shape: Solid
    placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip() or type(self.placement) is not Placement:
            raise ValueError("Specify body name and rigid pose")
        require_solid(self.shape)

    @property
    def bounds_m(self):
        return bounds_m(self.shape, self.placement)

    def contains(self, point_m):
        """Strict interior of each supplied position. Never infer between samples."""
        xyz = self.placement.local_position(point_m)
        mask = inside(self.shape, *np.moveaxis(xyz, -1, 0), error_m=self.placement.local_roundoff_m(point_m))
        return bool(mask) if xyz.ndim == 1 else mask

    @property
    def faces(self):
        """Outward surfaces available for continuous intersection."""
        shape = self.shape
        if isinstance(shape, Box):
            a, b = shape.width_m/2, shape.depth_m/2
            return tuple(box_faces(((-a, a), (-b, b), (0., shape.length_m)), self.placement, self.name))
        hole = bore(shape)
        if isinstance(hole, Cylinder) and isinstance(shape.base, Cylinder) and len(shape.tools) == 1:
            shape = shape.base
        if isinstance(shape, (Cylinder, Frustum)):
            bottom = shape.bottom_m if isinstance(shape, Frustum) else shape.radius_m
            top = shape.top_m if isinstance(shape, Frustum) else None
            base = ObservationPlane.axial("radius", 0., radius_m=bottom,
                                          inner_radius_m=hole.radius_m if hole else 0.)
            return cylinder_faces(base.placed(self.placement, instance=self.name), shape.length_m, top_radius_m=top)
        raise ValueError(f"Continuous intersection unsupported for {type(shape).__name__}, discrete samples cannot exclude penetration")

    def placed(self, parent):
        return replace(self, placement=parent.compose(self.placement))


@dataclass(frozen=True)
class AxialPotential:
    """Two terminals on one solid. Normalized depth runs from local +z end to z=0.

    One continuous Dirichlet condition on the full exterior, including bore walls.
    Fractions are explicitly supplied, never inferred from material or terminal names.
    """
    front: str
    back: str
    fractions: tuple[tuple[float, float], ...] = field(metadata={
        "sweep": lambda profile, path: 0 < path[0] < len(profile.fractions)-1})

    def __post_init__(self):
        rows = tuple(vector(row, 2) for row in self.fractions)
        if (not all(type(k) is str and k.strip() for k in (self.front, self.back))
                or self.front == self.back or len(rows) < 2 or rows[0] != (0., 0.) or rows[-1] != (1., 1.)
                or any(x >= y or a > b for (x, a), (y, b) in zip(rows, rows[1:]))):
            raise ValueError("Specify distinct terminals and an increasing normalized voltage profile")
        object.__setattr__(self, "fractions", rows)

    def depth(self, body):
        """Affine coefficients of normalized depth in world coordinates."""
        shape = body.shape.base if bore(body.shape) is not None else body.shape
        if not isinstance(shape, (Box, Cylinder, Frustum, EllipticCylinder)):
            raise ValueError("Axial profile requires known planar ends")
        axis = -body.placement.rotation[:, 2] / shape.length_m
        return axis, float(1-axis @ body.placement.translation_m)

    def potential_v(self, body, points_m, *, front_v, back_v):
        axis, offset = self.depth(body)
        depth = np.asarray(points_m) @ axis + offset
        return real64(front_v) + np.interp(depth, *zip(*self.fractions)) * (real64(back_v)-front_v)


@dataclass(frozen=True)
class Electrode:
    body: Body
    group: str | AxialPotential

    def __post_init__(self):
        if type(self.body) is Body and type(self.group) is AxialPotential:
            self.group.depth(self.body)
        elif type(self.body) is not Body or type(self.group) is not str or not self.group.strip():
            raise ValueError("Electrode requires solid and named potential group")

    @property
    def terminals(self):
        return (self.group,) if isinstance(self.group, str) else (self.group.front, self.group.back)


def facing_plates(outline_yz, *, gap_m, thickness_m, group, name="", aperture=None,
                  start_bridge_m=0., end_bridge_m=0.):
    """Opposed plates or one slotted body. Bridges span the x gap at the low/high y ends."""
    gap, wall = real64(gap_m), real64(thickness_m)
    start, end = real64(start_bridge_m), real64(end_bridge_m)
    if min(gap, wall) <= 0 or min(start, end) < 0:
        raise ValueError("Specify positive plate dimensions and nonnegative bridge widths")

    def blank(thickness):
        stock = Extrude(outline_yz, thickness)
        if aperture is None:
            return stock
        hole = Moved(Extrude(aperture, 3*thickness), Placement(translation_m=(0., 0., -thickness)))
        return Boolean("difference", stock, (hole,))

    if not (start or end):
        shape = blank(wall)
        prefix = name+"_" if name else ""
        return tuple(Electrode(Body(prefix+side, shape, Placement(YZ_TO_X, (x, 0., 0.))), group)
                     for side, x in (("left", -gap/2-wall), ("right", gap/2)))

    span = gap + 2*wall
    stock = Moved(blank(span), Placement(YZ_TO_X, (-span/2, 0., 0.)))
    lo, hi = bounds_m(stock, Placement())
    if start+end >= hi[1]-lo[1]:
        raise ValueError("The bridge widths must leave an open beam channel")
    # Extend the tool beyond free ends, including both z faces, to avoid grid caps.
    a = lo[1]+start if start else lo[1]-wall
    b = hi[1]-end if end else hi[1]+wall
    cut = Box(gap, b-a, hi[2]-lo[2]+2*wall)
    tool = Moved(cut, Placement(translation_m=(0., (a+b)/2, lo[2]-wall)))
    return (Electrode(Body(name or "pair", Boolean("difference", stock, (tool,))), group),)


@dataclass(frozen=True)
class BodySet:
    """Installed solids without any claim about terminals or grounding."""
    name: str
    members: tuple[tuple[str, Body], ...]

    def __post_init__(self):
        members = tuple(self.members)
        if (not self.name.strip() or not members or any(not k.strip() or type(b) is not Body for k,b in members)
                or len({(k,b.name) for k,b in members}) != len(members)):
            raise ValueError("Specify distinct installed bodies")
        object.__setattr__(self, "members", members)

    @property
    def groups(self):
        return {(name, b.name): None for name, b in self.members}


@dataclass(frozen=True)
class ElectrodeSet:
    """Installed bodies with instance-local groups, detached from their owners."""
    name: str
    members: tuple[tuple[str, Electrode], ...]

    def __post_init__(self):
        members = tuple((name, e) for name, e in self.members)
        if not members or type(self.name) is not str or not self.name.strip():
            raise ValueError("Electrode set requires name and members")
        keys = set()
        for instance, electrode in members:
            if type(instance) is not str or not instance.strip() or type(electrode) is not Electrode:
                raise ValueError("Specify instance name and solid electrode")
            key = instance, electrode.body.name
            if key in keys:
                raise ValueError(f"Duplicate electrode body {key}")
            keys.add(key)
        object.__setattr__(self, "members", members)

    @classmethod
    def local(cls, name, electrodes):
        return cls(name, tuple((name, e) for e in electrodes))

    @property
    def groups(self):
        return {(name, e.body.name): e.group if isinstance(e.group, str) else list(e.terminals)
                for name, e in self.members}


def physical_name(key):
    """Keep installed paths readable, escaping a slash inside a local name."""
    instance, local = key
    return quote(instance) + "/" + quote(local, safe="")


def potential_groups(bodies, grids=()):
    """First occurrence in the installed geometry, including grid-only groups."""
    keys = [(instance, group) for instance, e, *_ in bodies for group in e.terminals]
    return tuple(dict.fromkeys(keys + [(g.plane.instance, g.group) for g in grids]))


def members(geometry):
    """The projection boundary never follows attributes on a design or layout."""
    if type(geometry) is not ElectrodeSet:
        raise TypeError("Projection requires independent ElectrodeSet")
    return geometry.members


def require_axial_half_turn(geometry, *, center_xy_m):
    """Prove half-turn symmetry of the installed solids and wiring about a z-parallel axis."""
    cx, cy = vector(center_xy_m, 2)
    bodies, turned = defaultdict(list), defaultdict(list)
    for instance, electrode in members(geometry):
        body = electrode.body
        x, y, z = body.placement.translation_m
        rotation = body.placement.rotation
        shape = body.shape
        key = instance, electrode.group, shape, z
        before = tuple(rotation.flat)
        after = tuple((rotation * np.array([[-1], [-1], [1]])).flat)
        # Only known coaxial solids can match themselves without a rotated copy.
        if (not np.any(rotation[2, :2]) and not np.any(rotation[:2, 2])
                and (isinstance(shape, (Box, Cylinder, EllipticCylinder, Frustum))
                     or (bore(shape) and len(shape.tools) == 1))):
            before = after = min(before, after)
        bodies[key, before].append((x, y))
        turned[key, after].append((x, y))
    for key, positions in bodies.items():
        opposite = turned.get(key, ())
        if len(positions) != len(opposite):
            raise ValueError("Unpaired orientation or tilted solid lacks half-turn symmetry")
        # A half turn reverses lexicographic order. Compare represented midpoints,
        # since subtracting the axis separately can round two equal offsets differently.
        for (x, y), (u, v) in zip(sorted(positions), sorted(opposite, reverse=True)):
            if (x+u)/2 != cx or (y+v)/2 != cy:
                raise ValueError("Body or wiring lacks half-turn symmetry about the domain axis")


@dataclass(frozen=True)
class IdealGrid:
    """An explicitly requested finite equipotential surface with free passage."""
    plane: ObservationPlane
    group: str

    def __post_init__(self):
        if type(self.plane) is not ObservationPlane or type(self.group) is not str or not self.group.strip():
            raise ValueError("Ideal grid requires independent plane and potential group")
        if self.plane.radius_m is None and self.plane.half_widths_m is None:
            raise ValueError("Ideal grid requires finite aperture")
        if self.plane.inner_radius_m:
            raise ValueError("Ideal grid requires disk or rectangle, cannot fill annulus")

    @property
    def placement(self):
        return self.plane.placement

    @property
    def bounds_m(self):
        p = self.plane
        if p.radius_m is None:
            d = abs(self.placement.rotation[:, :2]) @ p.half_widths_m
        else:
            d = p.radius_m*np.sqrt(np.maximum(0., 1-np.square(p.normal)))
        return p.center_m-d, p.center_m+d


def grid_members(grids):
    result = tuple(grids)
    if any(type(g) is not IdealGrid for g in result) or len({g.plane.key for g in result}) != len(result):
        raise ValueError("Declare grid purpose and unique local plane name")
    return result


def definition_signature(definition):
    """Persistent definition binding for geometry exchanged without its design history."""
    from dataclasses import fields, is_dataclass
    from hashlib import sha256
    import json

    def values(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if is_dataclass(x):
            return [type(x).__name__, *(values(getattr(x, f.name)) for f in fields(x) if f.init)]
        if isinstance(x, tuple):
            return [values(v) for v in x]
        return x

    return sha256(json.dumps(values(definition), allow_nan=False, separators=(",", ":")).encode()).hexdigest()
