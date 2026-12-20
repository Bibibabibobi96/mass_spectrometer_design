"""Closed Cartesian covers. A cover has no electrode, boundary or path semantics."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..physics.quantities import real64, vector
from .curves import polyline_m
from .placement import Placement, unit_vector, xyz


@dataclass(frozen=True, order=True)
class Extent:
    low_m: tuple[float, float, float]
    high_m: tuple[float, float, float]

    def __post_init__(self):
        low, high = vector(self.low_m, 3), vector(self.high_m, 3)
        if any(a >= b for a, b in zip(low, high)):
            raise ValueError("Expected positive 3D span")
        object.__setattr__(self, "low_m", low)
        object.__setattr__(self, "high_m", high)

    @classmethod
    def around(cls, points_m, *, margin_m=0.):
        p, margin = xyz(points_m), real64(margin_m)
        if p.ndim != 2 or not len(p) or margin < 0:
            raise ValueError("Specify nonempty points and nonnegative margin")
        return cls(p.min(axis=0)-margin, p.max(axis=0)+margin)

    @property
    def corners_m(self):
        return np.array(list(product(*zip(self.low_m, self.high_m))))

    def placed(self, pose: Placement):
        return Extent.around(pose.position(self.corners_m))

    def section_m(self, frame: Placement):
        """Ordered local (u,v) vertices where the box meets z=0, including tangencies."""
        corners = self.corners_m
        p = frame.local_position(corners)
        p[np.abs(p[:, 2]) <= frame.local_roundoff_m(corners)[:, 2], 2] = 0.
        points = list(p[p[:, 2] == 0., :2])
        for i, a in enumerate(p):
            for bit in (1, 2, 4):  # adjacent corners differ in one Cartesian coordinate
                b = p[i ^ bit]
                if a[2] < 0 < b[2]:
                    points.append(a[:2] + (b[:2]-a[:2])*(-a[2]/(b[2]-a[2])))
        uv = np.array(points).reshape(-1, 2)
        if len(uv) < 3:
            return uv
        x, y = (uv-uv.mean(axis=0)).T
        return uv[np.argsort(np.arctan2(y, x))]

    def contains(self, point_m):
        return all(a <= p <= b for a, p, b in zip(self.low_m, vector(point_m, 3), self.high_m))

    def encloses(self, other):
        return self.contains(other.low_m) and self.contains(other.high_m)

    def intersects(self, other, *, volume=False):
        span = np.minimum(self.high_m, other.high_m) - np.maximum(self.low_m, other.low_m)
        return bool(np.all(span > 0 if volume else span >= 0))

    def _subtract(self, other):
        """Peel each side once. Only positive-volume remainders need another cover."""
        if not self.intersects(other, volume=True):
            yield self
            return
        lo, hi = list(self.low_m), list(self.high_m)
        for i, (a, b) in enumerate(zip(other.low_m, other.high_m)):
            if lo[i] < a:
                yield Extent(lo, hi[:i]+[a]+hi[i+1:])
                lo[i] = a
            if hi[i] > b:
                yield Extent(lo[:i]+[b]+lo[i+1:], hi)
                hi[i] = b

    def covered_by(self, boxes):
        remaining = [self]
        for box in boxes:
            remaining = [piece for part in remaining for piece in part._subtract(box)]
            if not remaining:
                return True
        return False


def transition(first, second, *, margin_m):
    """Enclose both finite apertures and the straight hull between them, without guessing a bend."""
    points = []
    for plane in first, second:
        if plane.radius_m is not None:
            span = plane.radius_m*np.sqrt(np.maximum(0., 1.-np.square(plane.normal)))
        elif plane.half_widths_m is not None:
            u, v = plane.half_widths_m
            span = u*np.abs(plane.width_axis)+v*np.abs(np.cross(plane.normal, plane.width_axis))
        else:
            raise ValueError("Transition requires two finite apertures")
        points.extend((plane.center_m-span, plane.center_m+span))
    return Extent.around(points, margin_m=margin_m)


def sections(path, *, first_axis, deflection_m, placement=Placement(), twist_rad_m=0.):
    """Discrete parallel transport. Each station is identified by branch and chord distance."""
    points = polyline_m(path, deflection_m=deflection_m)
    if points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(len(points))))
    twist = real64(twist_rad_m)
    u = np.asarray(unit_vector(first_axis))
    previous, distance = None, 0.
    for origin, delta in zip(points, np.diff(points, axis=0)):
        length = np.linalg.norm(delta)
        if not length:
            raise ValueError("Zero chord length, subdivide or branch")
        z = delta/length
        if previous is not None:
            bisector = z+previous
            if np.linalg.norm(bisector) <= 1e-12:
                raise ValueError("Reversal cusp requires branches for transverse axis")
            u = u-2*(u @ bisector)/(bisector @ bisector)*bisector
        u = u-(u @ z)*z
        if np.linalg.norm(u) <= 1e-12:
            raise ValueError("First transverse axis parallel to path")
        u /= np.linalg.norm(u)
        angle = distance*twist
        x = np.cos(angle)*u+np.sin(angle)*np.cross(z, u)
        frame = Placement(np.column_stack((x, np.cross(z, x), z)), origin)
        yield distance, length, placement.compose(frame)
        previous, distance = z, distance+length


def corridor(path, *, radius_m, deflection_m, placement=Placement()):
    """Conservative swept circular cover, including the path-to-chord error."""
    radius = real64(radius_m)
    if radius <= 0:
        raise ValueError("Corridor radius must be positive")
    p = polyline_m(path, deflection_m=deflection_m)
    if p.shape[1] == 2:
        p = np.column_stack((p, np.zeros(len(p))))
    p = placement.position(p)
    return tuple(Extent.around((a, b), margin_m=radius+real64(deflection_m)) for a, b in zip(p, p[1:]))
