"""Supporting surfaces and one-sided membership of installed material."""

from dataclasses import replace

import numpy as np

from ..physics.quantities import array64
from .electrodes import Body
from .intersections import polynomial_crossings
from .placement import Placement
from .shapes import EllipticSide, ObservationPlane, TorusSide, inside_faces
from .solids import (Boolean, Box, ConvexPolyhedron, Cylinder, EllipticCylinder, Frustum, Moved,
                     Revolve, profile_distance, straight_meridian)


def section_points(frame, u_m, v_m):
    """Experiment positions on the local XY plane. Shape (nv, nu, 3)."""
    axes = array64(u_m), array64(v_m)
    if any(a.ndim != 1 or not a.size or np.any(np.diff(a) <= 0) for a in axes):
        raise ValueError("Section requires two increasing local axes")
    u, v = np.meshgrid(*axes)
    return frame.position(np.stack((u, v, np.zeros_like(u)), axis=-1))


def section(body, frame, u_m, v_m):
    """Sample material on the local z=0 plane. No projected off-plane geometry."""
    points = section_points(frame, u_m, v_m)
    if isinstance(body.shape, (Box, Cylinder, Frustum)) or straight_meridian(body.shape) is not None:
        return clearance_m(body, points)
    return np.where(body.contains(points), -1., 1.)  # signs only


def clearance_m(body, points_m):
    """Signed Euclidean distance to a finite solid. Negative inside, positive outside."""
    shape = body.shape
    p = body.placement.local_position(points_m)
    profile = straight_meridian(shape)
    if profile is not None:
        return profile_distance(profile, np.hypot(p[..., 0], p[..., 1]), p[..., 2])
    if isinstance(shape, Box):
        half = np.array([shape.width_m, shape.depth_m, shape.length_m]) / 2
        d = np.abs(p - (0., 0., half[2])) - half
        return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(np.max(d, axis=-1), 0)
    if not isinstance(shape, (Cylinder, Frustum)):
        raise ValueError("No reliable surface distance, use material occupancy")
    # Distance to a meridian segment or either of the two finite end disks.
    r, z = np.hypot(p[..., 0], p[..., 1]), p[..., 2]
    h = shape.length_m
    a, b = (shape.bottom_m, shape.top_m) if isinstance(shape, Frustum) else (shape.radius_m,)*2
    u = np.clip(((r-a)*(b-a) + z*h)/((b-a)**2+h*h), 0., 1.)
    side = np.hypot(r-a-u*(b-a), z-u*h)
    ends = np.minimum(np.hypot(np.maximum(r-a, 0.), z), np.hypot(np.maximum(r-b, 0.), z-h))
    d = np.minimum(side, ends)
    return np.where(body.contains(points_m), -d, d)


def _parts(body):
    shape = body.shape
    if isinstance(shape, Moved):
        yield replace(body, shape=shape.shape, placement=body.placement.compose(shape.placement))
    elif isinstance(shape, Boolean):
        for i, piece in enumerate((shape.base, *shape.tools)):
            yield replace(body, name=f"{body.name}/{i}", shape=piece)


def supporting_faces(body):
    """Candidates only. Boolean cuts, seams and overlapping leaves require membership."""
    shape = body.shape
    if isinstance(shape, (Moved, Boolean)):
        for part in _parts(body):
            yield from supporting_faces(part)
    elif isinstance(shape, Revolve) and shape.ring is not None:
        r, level, a = shape.ring
        pose = body.placement.compose(Placement(translation_m=(0., 0., level)))
        yield TorusSide(body.name, pose, r, a)
    elif isinstance(shape, EllipticCylinder):
        for key, z, sign in (("z-", 0., -1), ("z+", shape.length_m, 1)):
            yield ObservationPlane(key, (0., 0., z), normal=(0., 0., sign)).placed(
                body.placement, instance=body.name)
        yield EllipticSide(body.name, body.placement, (shape.x_radius_m, shape.y_radius_m))
    elif isinstance(shape, ConvexPolyhedron):
        for i, (x, y, z, d) in enumerate(dict.fromkeys(shape.planes)):
            n = np.asarray((x, y, z))
            yield ObservationPlane(str(i), -d*n, normal=n).placed(body.placement, instance=body.name)
    else:
        yield from body.faces


def occupies(body: Body, point_m, towards):
    """Material on the specified side of a boundary, without displacing the point."""
    shape = body.shape
    if isinstance(shape, Moved):
        return occupies(next(_parts(body)), point_m, towards)
    if isinstance(shape, Boolean):
        sides = (occupies(part, point_m, towards) for part in _parts(body))
        if shape.operation == "difference":
            return next(sides) and not any(sides)
        return any(sides) if shape.operation == "union" else all(sides)
    faces = tuple(supporting_faces(body))
    return inside_faces(faces, point_m, towards, open_faces=faces)


def entering(body, point_m, direction):
    return (occupies(body, point_m, direction)
            and not occupies(body, point_m, np.negative(direction)))


def segment_entry(body, faces, start, delta):
    """First actual entrance on a segment using the body's precomputed supporting faces."""
    def segment(u):
        point = start + np.asarray(u)[..., None]*delta
        return point, np.broadcast_to(delta, point.shape)

    hits = polynomial_crossings(faces, segment, 0., 1., degree=1)
    for u, face, point, _, _ in sorted(hits, key=lambda h: h[0]):
        if face.in_aperture(point) and entering(body, point, delta):
            return u, face.key, tuple(point)
    return None
