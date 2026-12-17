"""Scaling for the project frame and manufactured MR profiles."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq

from ...physics.quantities import array64, integer, real64, vector


@dataclass(frozen=True)
class StripeEdge:
    """Parametric edge in local (slow y, fast z) coordinates, in metres."""

    knots: tuple[float, ...]
    points_m: tuple[tuple[float, float], ...]
    order: int

    def __post_init__(self):
        order = integer(self.order)
        knots = tuple(map(real64, self.knots))
        points = tuple(vector(point, 2) for point in self.points_m)
        if (order < 2 or len(points) < order or len(knots) != len(points) + order
                or any(b < a for a, b in zip(knots, knots[1:]))
                or knots[order-1] >= knots[-order]):
            raise ValueError("invalid stripe spline dimensions or knots")
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "points_m", points)
        object.__setattr__(self, "order", order)

    def scaled(self, factor: float):
        factor = _scale(factor)
        return StripeEdge(self.knots, tuple(tuple(factor * x for x in point)
                                          for point in self.points_m), self.order)

    def z_m(self, y_m: float) -> float:
        y_m = real64(y_m)
        curve = BSpline(self.knots, self.points_m, self.order - 1, extrapolate=False)
        start = self.knots[self.order - 1]
        end = self.knots[-self.order]
        y0, y1 = float(curve(start)[0]), float(curve(end)[0])
        low, high = min(y0, y1), max(y0, y1)
        endpoint_tolerance_m = 4e-12 * (high - low)
        if not low - endpoint_tolerance_m <= y_m <= high + endpoint_tolerance_m:
            raise ValueError("outside the manufactured stripe edge")
        y_m = min(high, max(low, y_m))
        parameter = brentq(lambda p: float(curve(p)[0]) - y_m, start, end, xtol=1e-14)
        return float(curve(parameter)[1])


@dataclass(frozen=True)
class MRGeometry:
    """MR envelope and registered longitudinal profiles of the frozen design."""

    frame: str
    scale: float
    origin_m: tuple[float, float, float]
    mirror_length_y_m: float
    mirror_half_separation_m: float
    mirror_width_x_m: float
    mirror_slot_length_y_m: float
    mirror_slot_width_x_m: float
    mirror_thickness_m: tuple[float, ...]
    mirror_gaps_m: tuple[float, ...]
    drift_length_m: float
    stripe_edges: tuple[StripeEdge, ...]
    set_1_upper_z_m: float

    def __post_init__(self):
        object.__setattr__(self, "origin_m", vector(self.origin_m, 3))
        object.__setattr__(self, "set_1_upper_z_m", real64(self.set_1_upper_z_m))
        for name in ("scale", "mirror_length_y_m", "mirror_half_separation_m", "mirror_width_x_m",
                     "mirror_slot_length_y_m", "mirror_slot_width_x_m", "drift_length_m"):
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        thickness = tuple(map(real64, self.mirror_thickness_m))
        gaps = tuple(map(real64, self.mirror_gaps_m))
        edges = tuple(self.stripe_edges)
        if not thickness or min(thickness) <= 0 or any(gap < 0 for gap in gaps):
            raise ValueError("invalid mirror thicknesses or gaps")
        if len(edges) != 3 or not all(isinstance(edge, StripeEdge) for edge in edges):
            raise ValueError("the two stripe paths require three spline edges")
        object.__setattr__(self, "mirror_thickness_m", thickness)
        object.__setattr__(self, "mirror_gaps_m", gaps)
        object.__setattr__(self, "stripe_edges", edges)

    def scaled(self, factor: float):
        factor = _scale(factor)
        return MRGeometry(
            self.frame, self.scale * factor, self.origin_m,
            factor * self.mirror_length_y_m, factor * self.mirror_half_separation_m,
            factor * self.mirror_width_x_m, factor * self.mirror_slot_length_y_m,
            factor * self.mirror_slot_width_x_m,
            tuple(factor * length for length in self.mirror_thickness_m),
            tuple(factor * length for length in self.mirror_gaps_m),
            factor * self.drift_length_m, tuple(edge.scaled(factor) for edge in self.stripe_edges),
            factor * self.set_1_upper_z_m,
        )

    def stripe_1_path_m(self, y_m):
        """Path through the positive and negative faces at a common bias."""
        return 2 * (self.set_1_upper_z_m - self.stripe_edges[0].z_m(y_m))

    def stripe_2_path_m(self, y_m):
        lower, upper = self.stripe_edges[1:]
        return 2 * (upper.z_m(y_m) - lower.z_m(y_m))

    def points_m(self, positions_m, *, factor: float):
        return scale_points(positions_m, factor=factor, origin_m=self.origin_m)


def _scale(value):
    ratio = real64(value)
    if ratio <= 0:
        raise ValueError("space scale must be finite and positive")
    return ratio


def scale_points(positions_m, *, factor: float, origin_m=(0., 0., 0.)):
    origin = array64(origin_m)
    positions = array64(positions_m)
    if origin.shape != (3,) or not positions.ndim or positions.shape[-1] != 3:
        raise ValueError("expected XYZ coordinates")
    return origin + _scale(factor) * (positions - origin)


def scale_polynomial(coefficients, *, factor: float):
    """Scale a local graph z(y) with ascending coefficients in SI units."""
    ratio = _scale(factor)
    return tuple(real64(value) * ratio ** (1 - degree) for degree, value in enumerate(coefficients))


def from_physical_model(model) -> MRGeometry:
    """Read the explicit geometry fields of the frozen MR input at the SI boundary."""
    def metres(mm):
        return real64(mm) * 1e-3

    frame = model["coordinate_system"]["frame_id"]
    mirror = model["mirror"]
    stripe = model["dual_stripe"]["theory_profile"]
    edges = tuple(
        StripeEdge(tuple(edge["knots"]),
                   tuple(tuple(map(metres, row)) for row in edge["control_points_yz_mm"]),
                   edge["order"])
        for band in ("set_1", "set_2")
        for edge in (stripe[band]["lower_edge"], stripe[band]["upper_edge"])
        if edge["basis"] == "cubic_bspline"
    )
    return MRGeometry(
        frame, 1.0, (0., 0., 0.),
        metres(mirror["length_y_mm"]), metres(mirror["half_separation_mm"]),
        metres(mirror["outer_width_x_mm"]), metres(mirror["beam_slot"]["length_y_mm"]),
        metres(mirror["beam_slot_width_mm"]),
        tuple(map(metres, mirror["electrode_thicknesses_mm"])),
        tuple(map(metres, mirror["inter_electrode_gaps_mm"])),
        metres(model["dual_stripe_l0"]["manufactured_design_abs_drift_length_L_mm"]), edges,
        metres(stripe["set_1"]["upper_edge"]["z_mm"]),
    )
