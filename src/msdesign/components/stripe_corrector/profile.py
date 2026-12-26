"""One interval in local (y,z). No installed copies or automatic path multiplicity."""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.optimize import brentq

from ...geometry.curves import BSplineCurve, Line, Path, bezier_spans, bisect_bezier
from ...geometry.placement import scale_factor
from ...physics.kinematics import barrier_factors
from ...physics.quantities import real64


def _check_width(lower, upper):
    """Certify positive width by separating Bézier hulls, including between the end cuts."""
    stack = [(np.asarray(a), np.asarray(b)) for a in bezier_spans(lower) for b in bezier_spans(upper)
             if a[0][0] < b[-1][0] and b[0][0] < a[-1][0]]
    while stack:
        a, b = stack.pop()
        if a[0, 0] >= b[-1, 0] or b[0, 0] >= a[-1, 0] or a[:, 1].max() < b[:, 1].min():
            continue
        # A sloping separator also handles narrow parallel strips without tiny steps.
        dy, dz = a[-1]-a[0]
        normal = np.array([-dz, dy])
        if (a @ normal).max() < (b @ normal).min():
            continue
        if a[:, 1].min() >= b[:, 1].max() or max(dy, b[-1, 0]-b[0, 0]) <= 1e-12:
            raise ValueError("Stripe edges cross or cannot be separated")
        if dy >= b[-1, 0]-b[0, 0]:
            stack.extend((half, b) for half in bisect_bezier(a))
        else:
            stack.extend((a, half) for half in bisect_bezier(b))


def _stripe_z_m(edge, y_m):
    """Invert only the single-valued local y branch admitted by the local design."""
    y_m = real64(y_m)
    low, high = sorted((edge.control_points_m[0][0], edge.control_points_m[-1][0]))
    endpoint_tolerance_m = 4e-12 * (high - low)
    if not low - endpoint_tolerance_m <= y_m <= high + endpoint_tolerance_m:
        raise ValueError("outside the stripe edge")
    if y_m <= low:
        return edge.control_points_m[0][1]
    if y_m >= high:
        return edge.control_points_m[-1][1]
    parameter = brentq(lambda p: float(edge.position_m(p)[0]) - y_m,
                       *edge.parameter_range, xtol=1e-14)
    return float(edge.position_m(parameter)[1])


def _edge_axis(edge, path):
    """Only the end Y coordinates are shared across the two edges."""
    return path[0] != "control_points_m" or path[2] != 0 or 0 < path[1] < len(edge.control_points_m)-1


def _flat(edge, z):
    points = tuple((edge.control_points_m[i][0], z) for i in (0, -1))
    return BSplineCurve(degree=1, knots=(0., 0., 1., 1.), control_points_m=points)


@dataclass(frozen=True)
class StripeProfile:
    geometric_inputs_only = True
    lower: BSplineCurve = field(metadata={"sweep": lambda p, path: _edge_axis(p.lower, path)})
    upper: BSplineCurve = field(metadata={"sweep": lambda p, path: _edge_axis(p.upper, path)})

    def __post_init__(self):
        for key in ("lower", "upper"):
            edge = getattr(self, key)
            if type(edge) is not BSplineCurve or len(edge.control_points_m[0]) != 2:
                raise ValueError("Expected a spline in local y,z")
            dy = np.diff([p[0] for p in edge.control_points_m])
            if np.all(dy < 0):
                object.__setattr__(self, key, edge.reversed())
            elif not np.all(dy > 0):
                raise ValueError("Stripe inversion requires monotonic y controls")
        for index in (0, -1):
            y, z = self.lower.control_points_m[index]
            other_y, top = self.upper.control_points_m[index]
            if abs(y-other_y) > 1e-12 or z >= top:
                raise ValueError("Edges must share the y range and enclose a positive width")
        _check_width(self.lower, self.upper)

    @classmethod
    def flat_top(cls, lower, upper_z_m):
        return cls(lower, _flat(lower, upper_z_m))

    def scaled(self, factor):
        return StripeProfile(self.lower.scaled(factor), self.upper.scaled(factor))

    def require_separation(self, outer, *, low_m, high_m):
        """Prove the order on the common span and the clearances along both complete strips."""
        # End cuts may differ. Each strip must clear both limits even beyond the other end.
        for strip in (self, outer):
            _check_width(_flat(strip.lower, low_m), strip.lower)
            _check_width(strip.upper, _flat(strip.upper, high_m))
        _check_width(self.upper, outer.lower)

    def interval_m(self, y_m):
        low, high = _stripe_z_m(self.lower, y_m), _stripe_z_m(self.upper, y_m)
        if low >= high:
            raise ValueError("Edges cross or collapse at the requested coordinate")
        return low, high

    def width_m(self, y_m):
        low, high = self.interval_m(y_m)
        return high - low

    def transit_delay_s(self, y_m, *, species, energy_v, delta_v):
        """One crossing relative to field-free flight at the same incident axial energy."""
        if species.charge_c == 0:
            raise ValueError("Energy per unit charge requires a charged particle")
        barrier = np.sign(species.charge_c) * real64(delta_v)
        _, inverse = barrier_factors(energy_v, barrier)
        return float(self.width_m(y_m) * inverse / np.sqrt(2*abs(species.charge_to_mass_c_kg)))

    def extended(self, *, before_m=0., after_m=0.):
        """Preserve the active profile. Invert each parametric edge independently."""
        if not before_m and not after_m:
            return self
        return StripeProfile(*(edge.extended(before_m=before_m, after_m=after_m)
                               for edge in (self.lower, self.upper)))

    def outline(self):
        """Close at constant y on both ends, allowing only roundoff between edge endpoints."""
        lo, hi = self.lower.control_points_m, self.upper.control_points_m
        return Path((self.lower, Line(lo[-1], (lo[-1][0], hi[-1][1])), self.upper.reversed(),
                     Line((lo[0][0], hi[0][1]), lo[0])))


@dataclass(frozen=True)
class NormalizedProfile:
    """Dimensionless local shape with independently adjustable axial and drift scales."""
    geometric_inputs_only = True
    shape: StripeProfile = field(metadata={"unit": "1", "label": "Dimensionless profile"})
    length_m: float
    height_m: float
    start_m: float = 0.
    base_m: float = 0.

    def __post_init__(self):
        points = self.shape.lower.control_points_m
        if points[0][0] != 0 or points[-1][0] != 1 or min(real64(self.length_m), real64(self.height_m)) <= 0:
            raise ValueError("Normalized profile requires 0..1 and positive dimensions")
        real64(self.start_m)
        real64(self.base_m)

    def scaled(self, factor):
        f = scale_factor(factor)
        return NormalizedProfile(self.shape, f*self.length_m, f*self.height_m, f*self.start_m, f*self.base_m)

    def interval_m(self, y_m):
        return self.resolve().interval_m(y_m)

    def resolve(self):
        return self._resolved

    @cached_property
    def _resolved(self):
        def edge(curve):
            return BSplineCurve(degree=curve.degree, knots=curve.knots,
                                control_points_m=tuple((self.start_m + self.length_m*y,
                                                        self.base_m + self.height_m*z)
                                                       for y, z in curve.control_points_m))
        return StripeProfile(edge(self.shape.lower), edge(self.shape.upper))
