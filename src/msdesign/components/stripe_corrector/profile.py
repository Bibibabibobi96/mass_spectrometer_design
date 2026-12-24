"""One interval in local (y,z). No installed copies or automatic path multiplicity."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from ...geometry.curves import BSplineCurve, Line, Path
from ...physics.kinematics import barrier_factors
from ...physics.quantities import real64


def _stripe_z_m(edge, y_m):
    """Invert only the single-valued local y branch admitted by the local design."""
    y_m = real64(y_m)
    low, high = sorted((edge.control_points_m[0][0], edge.control_points_m[-1][0]))
    endpoint_tolerance_m = 4e-12 * (high - low)
    if not low - endpoint_tolerance_m <= y_m <= high + endpoint_tolerance_m:
        raise ValueError("outside the stripe edge")
    y_m = min(high, max(low, y_m))
    parameter = brentq(lambda p: float(edge.position_m(p)[0]) - y_m,
                       *edge.parameter_range, xtol=1e-14)
    return float(edge.position_m(parameter)[1])


@dataclass(frozen=True)
class StripeProfile:
    geometric_inputs_only = True
    lower: BSplineCurve
    upper: BSplineCurve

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

    @classmethod
    def flat_top(cls, lower, upper_z_m):
        points = tuple((lower.control_points_m[i][0], upper_z_m) for i in (0, -1))
        return cls(lower, BSplineCurve(degree=1, knots=(0., 0., 1., 1.), control_points_m=points))

    def scaled(self, factor):
        return StripeProfile(self.lower.scaled(factor), self.upper.scaled(factor))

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

    def outline(self, *, extend_start_m=0.):
        """Explicit straight end joins for a proposed plate, never a recovered CAD topology."""
        lo, hi = self.lower.control_points_m, self.upper.control_points_m
        length = real64(extend_start_m)
        if length < 0:
            raise ValueError("An extension cannot trim the active profile")
        tail = (Line(hi[0], lo[0]),)
        if length:
            y = lo[0][0]-length
            a, b = (y, hi[0][1]), (y, lo[0][1])
            tail = (Line(hi[0], a), Line(a, b), Line(b, lo[0]))
        return Path((self.lower, Line(lo[-1], hi[-1]), self.upper.reversed(), *tail))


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

    def resolve(self):
        def edge(curve):
            return BSplineCurve(degree=curve.degree, knots=curve.knots,
                                control_points_m=tuple((self.start_m + self.length_m*y,
                                                        self.base_m + self.height_m*z)
                                                       for y, z in curve.control_points_m))
        return StripeProfile(edge(self.shape.lower), edge(self.shape.upper))
