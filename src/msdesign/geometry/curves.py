"""Parametric geometry in local SI coordinates, independent of CAD and solvers."""

from dataclasses import dataclass
from functools import cached_property
from itertools import groupby

import numpy as np
from scipy.interpolate import BSpline, PPoly, insert

from ..physics.quantities import array64, integer, real64, vector
from .placement import scale_factor


@dataclass(frozen=True, kw_only=True)
class BSplineCurve:
    """Continuous clamped, non-rational B-spline. Repeated knots encode multiplicity."""

    degree: int
    knots: tuple[float, ...]
    control_points_m: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        degree = integer(self.degree)
        knots = tuple(map(real64, self.knots))
        points = array64(self.control_points_m)
        if points.ndim != 2 or points.shape[1] not in (2, 3):
            raise ValueError("控制点须为同维的二维或三维坐标")
        if degree < 1 or len(points) <= degree or len(knots) != len(points) + degree + 1:
            raise ValueError("样条次数、节点数和控制点数不符")
        if any(b < a for a, b in zip(knots, knots[1:])):
            raise ValueError("节点须按非降序排列")
        counts = [len(list(group)) for _, group in groupby(knots)]
        if (len(counts) < 2 or counts[0] != degree + 1 or counts[-1] != degree + 1
                or any(count > degree for count in counts[1:-1])):
            raise ValueError("仅支持端点夹持、内部连续的样条")
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "control_points_m", tuple(map(tuple, points.tolist())))

    @property
    def parameter_range(self):
        return self.knots[0], self.knots[-1]

    @cached_property
    def _spline(self):
        return BSpline(self.knots, self.control_points_m, self.degree, extrapolate=False)

    def position_m(self, parameter):
        """One coordinate vector or an array of vectors at the requested parameters."""
        t = array64(parameter)
        low, high = self.parameter_range
        if np.any((t < low) | (t > high)):
            raise ValueError("曲线参数超出定义域")
        return self._spline(t)

    def scaled(self, factor):
        return BSplineCurve(degree=self.degree, knots=self.knots,
                            control_points_m=np.multiply(self.control_points_m, scale_factor(factor)))


def _point(values):
    point = tuple(map(real64, values))
    if len(point) not in (2, 3):
        raise ValueError("坐标须为二维或三维")
    return point


def _fraction(value):
    t = array64(value)
    if np.any((t < 0) | (t > 1)):
        raise ValueError("路径参数须在 [0, 1] 内")
    return t


@dataclass(frozen=True)
class Line:
    start_m: tuple
    end_m: tuple
    parameter_range = (0., 1.)

    def __post_init__(self):
        a, b = _point(self.start_m), _point(self.end_m)
        if len(a) != len(b) or a == b:
            raise ValueError("线段端点须同维且不同")
        object.__setattr__(self, "start_m", a)
        object.__setattr__(self, "end_m", b)

    def position_m(self, t):
        return self.start_m + _fraction(t)[..., None] * np.subtract(self.end_m, self.start_m)


@dataclass(frozen=True)
class Arc:
    center_m: tuple
    radius_m: float
    start_rad: float
    sweep_rad: float
    parameter_range = (0., 1.)

    def __post_init__(self):
        object.__setattr__(self, "center_m", vector(self.center_m, 2))
        for key in ("radius_m", "start_rad", "sweep_rad"):
            object.__setattr__(self, key, real64(getattr(self, key)))
        if self.radius_m <= 0 or not 0 < abs(self.sweep_rad) < 2 * np.pi:
            raise ValueError("圆弧须有正半径，转角绝对值在 0 和一周之间")

    def position_m(self, t):
        angle = self.start_rad + _fraction(t) * self.sweep_rad
        return self.center_m + self.radius_m * np.stack((np.cos(angle), np.sin(angle)), axis=-1)


@dataclass(frozen=True)
class Helix:
    """Circular helix about local +z. One parameter unit is one turn."""
    radius_m: float
    pitch_m: float
    turns: float
    handedness: int = 1

    def __post_init__(self):
        for key in ("radius_m", "pitch_m", "turns"):
            object.__setattr__(self, key, real64(getattr(self, key)))
        object.__setattr__(self, "handedness", integer(self.handedness))
        if min(self.radius_m, self.pitch_m, self.turns) <= 0 or self.handedness not in (-1, 1):
            raise ValueError("螺旋尺寸与圈数须为正，旋向为正负一")

    @property
    def parameter_range(self):
        return 0., self.turns

    def position_m(self, t):
        t = array64(t)
        if np.any((t < 0) | (t > self.turns)):
            raise ValueError("超出螺旋圈数")
        angle = self.handedness * 2 * np.pi * t
        return np.stack((self.radius_m*np.cos(angle), self.radius_m*np.sin(angle), self.pitch_m*t), axis=-1)

    @property
    def curvature_m_inv(self):
        return self.radius_m / (self.radius_m**2 + (self.pitch_m/(2*np.pi))**2)

    def tube_surface(self, turns, azimuth_rad, radius_m):
        """Circular normal section. Angle zero points radially away from the helix axis."""
        center, phi, r = self.position_m(turns), array64(azimuth_rad), real64(radius_m)
        if phi.shape != center.shape[:-1] or r <= 0 or r*self.curvature_m_inv >= 1:
            raise ValueError("须按圈数逐点给角度，扫掠半径须为正且小于曲率半径")
        x, y, _ = np.moveaxis(center, -1, 0)
        radial = np.stack((x, y, np.zeros_like(x)), axis=-1)/self.radius_m
        tangent = np.stack((-self.handedness*y, self.handedness*x,
                            np.full_like(x, self.pitch_m/(2*np.pi))), axis=-1)
        tangent /= np.hypot(self.radius_m, self.pitch_m/(2*np.pi))
        normal = radial*np.cos(phi)[..., None] + np.cross(tangent, radial)*np.sin(phi)[..., None]
        return center + r*normal, normal, tangent


@dataclass(frozen=True)
class Polynomial:
    """Local SI graph with coefficients ordered from constant to highest power."""
    coefficients: tuple[float, ...]
    start_m: float
    stop_m: float

    def __post_init__(self):
        object.__setattr__(self, "coefficients", tuple(map(real64, self.coefficients)))
        object.__setattr__(self, "start_m", real64(self.start_m))
        object.__setattr__(self, "stop_m", real64(self.stop_m))
        if self.stop_m <= self.start_m or not self.coefficients:
            raise ValueError("多项式须有升幂系数和非空区间")

    @property
    def parameter_range(self):
        return self.start_m, self.stop_m

    def position_m(self, t):
        x = array64(t)
        if np.any((x < self.start_m) | (x > self.stop_m)):
            raise ValueError("多项式参数超出定义域")
        return np.stack((x, np.polynomial.polynomial.polyval(x, self.coefficients)), axis=-1)

    def scaled(self, factor):
        ratio = scale_factor(factor)
        coefficients = tuple(v * ratio**(1-i) for i, v in enumerate(self.coefficients))
        return Polynomial(coefficients, self.start_m*ratio, self.stop_m*ratio)

    def as_bspline(self):
        """Change basis to Bernstein on this interval, without fitting."""
        from math import comb
        a, (lo, hi) = self.coefficients, self.parameter_range
        n = max(1, len(a)-1)
        shifted = [(hi-lo)**j * sum(a[k]*comb(k, j)*lo**(k-j) for k in range(j, len(a))) for j in range(n+1)]
        points = [(lo + (hi-lo)*i/n, sum(shifted[j]*comb(i, j)/comb(n, j) for j in range(i+1)))
                  for i in range(n+1)]
        return BSplineCurve(degree=n, knots=(lo,)*(n+1)+(hi,)*(n+1), control_points_m=points)


@dataclass(frozen=True)
class Path:
    segments: tuple[Line | Arc | Polynomial | BSplineCurve | Helix, ...]

    def __post_init__(self):
        segments = tuple(self.segments)
        if not segments or any(type(s) not in (Line, Arc, Polynomial, BSplineCurve, Helix) for s in segments):
            raise ValueError("路径须由已定义的曲线组成")
        for a, b in zip(segments, segments[1:]):
            if np.linalg.norm(a.position_m(a.parameter_range[1])-b.position_m(b.parameter_range[0])) > 1e-12:
                raise ValueError("路径段不连续")
        object.__setattr__(self, "segments", segments)

    @classmethod
    def polygon(cls, *vertices):
        return cls(tuple(Line(a, b) for a, b in zip(vertices, vertices[1:] + vertices[:1])))

    def require_loop(self):
        first, last = self.segments[0], self.segments[-1]
        a = first.position_m(first.parameter_range[0])
        b = last.position_m(last.parameter_range[-1])
        if len(a) != 2 or np.linalg.norm(a-b) > 1e-12:
            raise ValueError("截面须为二维闭合轮廓")


def bezier_spans(curve, *, split_extrema=False):
    """Bézier controls in source order. Insert knots, never fit sampled data."""
    if type(curve) is Line:
        return ((curve.start_m, curve.end_m),)
    if type(curve) is Polynomial:
        curve = curve.as_bspline()
    if type(curve) is not BSplineCurve:
        raise TypeError("需要直线、多项式或非有理夹持样条")
    spline, degree = curve._spline, curve.degree
    knots, counts = np.unique(curve.knots, return_counts=True)
    cuts = dict(zip(knots[1:-1], counts[1:-1]))
    if split_extrema and degree > 1:
        # Some kernels bound Bézier edges by the poles. Put each extremum on an endpoint.
        eps = 64*np.finfo(float).eps*max(abs(knots[0]), abs(knots[-1]))
        for axis in spline.c.T:
            piece = PPoly.from_spline((spline.t, axis, degree))
            for t in piece.derivative().roots(discontinuity=False, extrapolate=False):
                if knots[0]+eps < t < knots[-1]-eps and all(abs(t-k) > eps for k in cuts):
                    cuts[t] = 0
    for t, count in sorted(cuts.items()):
        if count < degree:
            spline = insert(t, spline, m=degree-int(count))
    return tuple(tuple(map(tuple, spline.c[i:i+degree+1].tolist()))
                 for i in range(0, degree*(len(cuts)+1), degree))


def polyline_m(path, *, deflection_m, max_segments=100000):
    """Bound each arc sagitta or Bézier control hull. Helix height is linear in angle."""
    tol, limit = real64(deflection_m), integer(max_segments)
    if tol <= 0 or limit < 1:
        raise ValueError("弦偏差与分段上限须为正")
    first = path.segments[0]
    points = [first.position_m(first.parameter_range[0])]
    for segment in path.segments:
        if isinstance(segment, (Arc, Helix)):
            turn = segment.parameter_range[1]
            angle = abs(segment.sweep_rad) if isinstance(segment, Arc) else 2*np.pi*turn
            step = 4*np.arcsin(np.sqrt(min(.5, tol/(2*segment.radius_m))))
            if step == 0 or angle > step*(limit+1-len(points)):
                raise ValueError("圆弧分段上限不足")
            n = int(np.ceil(angle/step))
            points.extend(segment.position_m(np.linspace(0., turn, n+1)[1:]))
            continue
        stack = list(reversed(bezier_spans(segment)))
        while stack:
            if len(points)+len(stack) > limit+1:
                raise ValueError("轮廓分段上限不足")
            p = np.asarray(stack.pop())
            d = p[-1]-p[0]
            q = p-p[0]
            if d @ d:
                q -= np.clip((q @ d)/(d @ d), 0., 1.)[:, None]*d
            if np.linalg.norm(q, axis=1).max() <= tol:
                points.append(p[-1])
                continue
            left, right = [p[0]], [p[-1]]
            while len(p) > 1:
                p = (p[1:]+p[:-1])/2
                left.append(p[0])
                right.append(p[-1])
            stack.extend((right[::-1], left))
    return np.array(points)
