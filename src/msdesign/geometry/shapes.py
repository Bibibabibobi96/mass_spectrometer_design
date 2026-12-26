"""Oriented surfaces in local or experiment coordinates."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from math import atan2

import numpy as np

from ..physics.quantities import real64, vector
from .placement import Placement, project, projection_roundoff, scale_points, unit_vector, xyz


@dataclass(frozen=True)
class ObservationPlane:
    """The normal sets the positive crossing direction. A rectangle has a first edge axis."""

    @property
    def placement(self):
        """Use the declared width direction, with a deterministic roll for a circular aperture."""
        n = np.asarray(self.normal)
        u = self.width_axis
        if u is None:
            u = np.cross(np.eye(3)[np.argmin(abs(n))], n)
            u /= np.linalg.norm(u)
        return Placement(np.column_stack((u, np.cross(n, u), n)), self.center_m)

    name: str
    center_m: tuple[float, float, float]
    instance: str = "default"
    normal: tuple[float, float, float] = (0., 0., 1.)
    radius_m: float | None = None
    half_widths_m: tuple[float, float] | None = field(default=None, metadata={
        "label": "Width, height", "display_factor": 2., "hint": "Full lengths along both axes in the plane."})
    width_axis: tuple[float, float, float] | None = None
    inner_radius_m: float = 0.

    def __post_init__(self):
        if not all(isinstance(value, str) and value.strip() for value in self.key):
            raise ValueError("Plane requires instance and name")
        object.__setattr__(self, "center_m", vector(self.center_m, 3))
        object.__setattr__(self, "normal", unit_vector(self.normal))
        inner = real64(self.inner_radius_m)
        if inner < 0 or (inner and (self.radius_m is None or inner >= real64(self.radius_m))):
            raise ValueError("Annular inner radius must be nonnegative and below outer radius")
        object.__setattr__(self, "inner_radius_m", inner)
        if self.radius_m is not None:
            object.__setattr__(self, "radius_m", real64(self.radius_m))
            if self.radius_m <= 0:
                raise ValueError("Effective radius must be finite and positive")
        if self.half_widths_m is not None:
            widths = vector(self.half_widths_m, 2)
            if self.radius_m is not None or min(widths) <= 0 or self.width_axis is None:
                raise ValueError("Rectangle requires positive half widths and first axis without radius")
            axis = unit_vector(self.width_axis)
            if abs(np.dot(axis, self.normal)) > 1e-12:
                raise ValueError("First axis must be orthogonal to normal")
            object.__setattr__(self, "half_widths_m", widths)
            object.__setattr__(self, "width_axis", axis)
        elif self.width_axis is not None:
            raise ValueError("Only rectangles accept first axis")

    @classmethod
    def axial(cls, name, z_m, instance="default", *, center_xy_m=(0., 0.), radius_m=None,
              inner_radius_m=0., half_widths_m=None):
        return cls(name, (*center_xy_m, z_m), instance, radius_m=radius_m, half_widths_m=half_widths_m,
                   inner_radius_m=inner_radius_m,
                   width_axis=None if half_widths_m is None else (1., 0., 0.))

    @property
    def key(self):
        return self.instance, self.name

    @property
    def z_m(self):
        if self.normal != (0., 0., 1.):
            raise ValueError("Axial calculation requires positive z normal")
        return self.center_m[2]

    def placed(self, pose, *, instance):
        return replace(self, instance=instance, center_m=pose.position(self.center_m),
                       normal=pose.vector(self.normal),
                       width_axis=None if self.width_axis is None else pose.vector(self.width_axis))

    def scaled(self, factor, *, origin_m=(0., 0., 0.)):
        center = scale_points(self.center_m, factor=factor, origin_m=origin_m)
        factor = float(factor)
        return replace(self, center_m=center,
                       inner_radius_m=self.inner_radius_m * factor,
                       radius_m=None if self.radius_m is None else self.radius_m * factor,
                       half_widths_m=None if self.half_widths_m is None else np.multiply(self.half_widths_m, factor))

    @cached_property
    def coordinate_axis(self):
        """Index only for an exactly axis-aligned plane. Never snap a small tilt."""
        if self.normal.count(0.) == 2:
            return next(i for i, v in enumerate(self.normal) if v)

    def signed_distance_m(self, positions):
        points = xyz(positions)
        i = self.coordinate_axis
        if i is not None:
            return (points[..., i] - self.center_m[i])*self.normal[i]
        return project(points - self.center_m, self.normal)

    @cached_property
    def _height_axis(self):
        return np.cross(self.normal, self.width_axis)

    def in_aperture(self, positions):
        """Test the transverse projection, including the aperture edge, independent of depth."""
        delta = xyz(positions) - self.center_m
        if self.width_axis is not None:
            u, v = self.width_axis, self._height_axis
            a, b = self.half_widths_m
            return ((np.abs(project(delta, u))-a <= projection_roundoff(positions, u, self.center_m)) &
                    (np.abs(project(delta, v))-b <= projection_roundoff(positions, v, self.center_m)))
        if self.radius_m is not None:
            if self.normal[:2] == (0., 0.) and abs(self.normal[2]) == 1.:
                r = np.linalg.norm(delta[..., :2], axis=-1)
            else:
                r = np.linalg.norm(np.cross(delta, self.normal), axis=-1)
            err = self.radial_roundoff_m(positions)
            return (self.inner_radius_m-r <= err) & (r-self.radius_m <= err)
        return np.ones(delta.shape[:-1], dtype=bool)

    @cached_property
    def _transverse(self):
        return tuple(np.any(np.cross(np.eye(3), self.normal), axis=1))

    def radial_roundoff_m(self, positions):
        return projection_roundoff(positions, self._transverse, self.center_m)


@dataclass(frozen=True)
class RoundSide:
    """Finite cylinder or conical frustum along the base normal."""

    base: ObservationPlane
    length_m: float
    inward: bool = False
    top_radius_m: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "length_m", real64(self.length_m))
        if type(self.inward) is not bool:
            raise ValueError("Specify side normal")
        if self.top_radius_m is not None:
            object.__setattr__(self, "top_radius_m", real64(self.top_radius_m))
            if self.top_radius_m <= 0:
                raise ValueError("Top radius must be positive")
        if (type(self.base) is not ObservationPlane or self.base.radius_m is None
                or self.base.inner_radius_m or self.length_m <= 0):
            raise ValueError("Revolved side requires circular base and positive length")

    @property
    def key(self):
        return self.base.key

    def radial_m(self, positions):
        delta = xyz(positions) - self.base.center_m
        return delta - np.expand_dims(project(delta, self.base.normal), -1) * self.base.normal

    @property
    def slope(self):
        return 0. if self.top_radius_m is None else (self.top_radius_m-self.base.radius_m)/self.length_m

    def radius_m(self, positions):
        return self.base.radius_m + self.slope*self.base.signed_distance_m(positions)

    def signed_distance_m(self, positions):
        # The squared equation also finds the opposite cone. Clip by depth before use.
        d = (np.linalg.norm(self.radial_m(positions), axis=-1) - np.abs(self.radius_m(positions)))
        d /= np.hypot(1., self.slope)
        return -d if self.inward else d

    def in_aperture(self, positions):
        depth = self.base.signed_distance_m(positions)
        err = projection_roundoff(positions, self.base.normal, self.base.center_m)
        return (depth >= -err) & (depth-self.length_m <= err)


@dataclass(frozen=True)
class RadialSurface:
    """Sphere, or an infinite cylinder when a unit axis is supplied."""
    name: str
    center_m: tuple[float, float, float]
    radius_m: float
    axis: tuple[float, float, float] | None = None
    instance: str = "default"
    inward: bool = False

    def __post_init__(self):
        object.__setattr__(self, "center_m", vector(self.center_m, 3))
        object.__setattr__(self, "radius_m", real64(self.radius_m))
        if self.axis is not None:
            object.__setattr__(self, "axis", unit_vector(self.axis))
        if (self.radius_m <= 0 or type(self.inward) is not bool
                or not all(isinstance(s, str) and s.strip() for s in self.key)):
            raise ValueError("Specify a named, oriented surface of positive radius")

    @property
    def key(self):
        return self.instance, self.name

    def radial_m(self, positions):
        delta = xyz(positions)-self.center_m
        if self.axis is None:
            return delta
        return delta - np.expand_dims(project(delta, self.axis), -1)*self.axis

    def signed_distance_m(self, positions):
        d = np.linalg.norm(self.radial_m(positions), axis=-1)-self.radius_m
        return -d if self.inward else d

    def in_aperture(self, positions):
        return np.ones(xyz(positions).shape[:-1], dtype=bool)


@dataclass(frozen=True)
class EllipticSide:
    """Supporting quadric in scaled transverse coordinates. End planes clip the solid."""

    instance: str
    pose: Placement
    radii_m: tuple[float, float]

    def __post_init__(self):
        object.__setattr__(self, "radii_m", vector(self.radii_m, 2))
        if min(self.radii_m) <= 0 or not self.instance or type(self.pose) is not Placement:
            raise ValueError("Require a named elliptic cylinder with positive radii")

    @property
    def key(self):
        return self.instance, "ellipse"

    @property
    def radius_m(self):
        return min(self.radii_m)

    def radial_m(self, positions):
        return self.pose.local_position(positions)[..., :2]/self.radii_m*self.radius_m

    def signed_distance_m(self, positions):
        # A signed residual for root finding, not a Euclidean clearance.
        return np.linalg.norm(self.radial_m(positions), axis=-1)-self.radius_m

    def in_aperture(self, positions):
        return np.ones(xyz(positions).shape[:-1], dtype=bool)


@dataclass(frozen=True)
class TorusSide:
    """Supporting surface of a ring torus in the frame of the central circle."""
    instance: str
    pose: Placement
    major_m: float
    radius_m: float

    def __post_init__(self):
        if (not self.instance or type(self.pose) is not Placement
                or not real64(self.major_m) > real64(self.radius_m) > 0):
            raise ValueError("Require a regular ring torus")

    @property
    def key(self):
        return self.instance, "torus"

    def signed_distance_m(self, positions):
        p = self.pose.local_position(positions)
        return np.hypot(np.hypot(p[..., 0], p[..., 1])-self.major_m, p[..., 2])-self.radius_m

    def in_aperture(self, positions):
        return np.ones(xyz(positions).shape[:-1], dtype=bool)


Surface = ObservationPlane | RoundSide | RadialSurface | EllipticSide | TorusSide


def normal_at(surface: Surface, point_m):
    if isinstance(surface, ObservationPlane):
        return np.asarray(surface.normal)
    if isinstance(surface, TorusSide):
        p = surface.pose.local_position(point_m)
        p[:2] *= 1-surface.major_m/np.linalg.norm(p[:2])
        return surface.pose.vector(p/np.linalg.norm(p))
    radial = surface.radial_m(point_m)
    if isinstance(surface, EllipticSide):
        gradient = radial / surface.radii_m
        return surface.pose.vector((*np.divide(gradient, np.linalg.norm(gradient)), 0.))
    if isinstance(surface, RadialSurface):
        return radial / np.linalg.norm(radial) * (-1 if surface.inward else 1)
    n = radial / np.linalg.norm(radial) - surface.slope*np.asarray(surface.base.normal)
    return (-n if surface.inward else n) / np.hypot(1., surface.slope)


def _zero_within_roundoff(value, error):
    if np.ndim(value) == 0:
        return 0. if abs(value) <= error else value
    return np.where(np.abs(value) <= error, 0., value)


def boundary_distance_m(face: Surface, points):
    """Classify a sampled point. Continuous root finding uses raw signed distances."""
    if isinstance(face, TorusSide):
        error = np.linalg.norm(face.pose.local_roundoff_m(points), axis=-1)
        return _zero_within_roundoff(face.signed_distance_m(points), error+8*np.spacing(face.major_m))
    if isinstance(face, EllipticSide):
        error = face.pose.local_roundoff_m(points)[..., :2]
        return _zero_within_roundoff(face.signed_distance_m(points), np.linalg.norm(error, axis=-1))
    if isinstance(face, RadialSurface):
        axes = (1, 1, 1) if face.axis is None else np.any(np.cross(np.eye(3), face.axis), axis=1)
        err = projection_roundoff(points, axes, face.center_m)
        return _zero_within_roundoff(face.signed_distance_m(points), err)
    plane = face.base if isinstance(face, RoundSide) else face
    i = plane.coordinate_axis
    if i is None:
        err = projection_roundoff(points, plane.normal, plane.center_m)
    else:
        err = 8*np.finfo(float).eps*(abs(np.asarray(points, dtype=float)[..., i])+abs(plane.center_m[i]))
    if isinstance(face, RoundSide):
        err = (plane.radial_roundoff_m(points) + abs(face.slope)*err) / np.hypot(1., face.slope)
    return _zero_within_roundoff(face.signed_distance_m(points), err)


def normal_component(direction, normal):
    return _zero_within_roundoff(project(np.asarray(direction), normal), projection_roundoff(direction, normal))


def inside_faces(faces, point, towards=None, *, open_faces=()):
    """Intersect inward regions. At shared faces use the side entered without moving the point."""
    inside = True
    for face in faces:
        d = boundary_distance_m(face, point)
        if isinstance(d, np.ndarray):
            if towards is not None:
                raise ValueError("Select a directed side at one point at a time")
            inside = inside & (d < 0 if face in open_faces else d <= 0)
        else:
            if d == 0 and towards is not None:
                d = normal_component(towards, normal_at(face, point))
            if d > 0 or (d == 0 and face in open_faces):
                return False
    return inside


def cylinder_faces(base, length_m, *, top_radius_m=None):
    sides = (RoundSide(replace(base, inner_radius_m=0.), length_m, top_radius_m=top_radius_m),)
    if base.inner_radius_m:
        hole = replace(base, name="bore", radius_m=base.inner_radius_m, inner_radius_m=0.)
        sides += (RoundSide(hole, length_m, inward=True),)
    return (replace(base, name="z-", normal=np.negative(base.normal)),
            replace(base, name="z+", radius_m=top_radius_m or base.radius_m, center_m=base.center_m+length_m*np.asarray(base.normal)), *sides)


def box_faces(axes_m, placement, instance):
    """Outward finite faces of an installed rectangular grid."""
    center = [(axis[0]+axis[-1])/2 for axis in axes_m]
    widths = [(axis[-1]-axis[0])/2 for axis in axes_m]
    for i, axis in enumerate(axes_m):
        j, k = (i+1) % 3, (i+2) % 3
        for side, sign in ((0, -1), (-1, 1)):
            p = center.copy()
            p[i] = axis[side]
            face = ObservationPlane("xyz"[i]+("-" if sign < 0 else "+"), p,
                                    normal=np.eye(3)[i]*sign, half_widths_m=(widths[j], widths[k]),
                                    width_axis=np.eye(3)[j])
            yield face.placed(placement, instance=instance)


def check_connection(upstream, downstream, *, position_tolerance_m, angular_tolerance_rad,
                     offset_m=(0., 0., 0.), align_width=False, clear_points_m=None):
    """Optionally require co-directed first edges and a specified footprint at both apertures."""
    tolerance, angular = real64(position_tolerance_m), real64(angular_tolerance_rad)
    if min(tolerance, angular) < 0:
        raise ValueError("Interface tolerances must be nonnegative")
    displacement = np.subtract(downstream.center_m, upstream.center_m)
    residual = float(np.linalg.norm(displacement - vector(offset_m, 3)))
    a, b = upstream.normal, downstream.normal
    angle = atan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))
    if residual > tolerance or angle > angular:
        raise ValueError("Interface displacement or directed normal mismatch")
    if align_width:
        u, v = upstream.width_axis, downstream.width_axis
        if u is None or v is None or atan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v)) > angular:
            raise ValueError("Aperture first axis mismatch")
    if clear_points_m is not None:
        points = xyz(clear_points_m)
        if (points.ndim != 2 or not len(points) or not upstream.in_aperture(points).all()
                or not downstream.in_aperture(points + offset_m).all()):
            raise ValueError("Specified rays miss interface apertures")
    return residual, angle
