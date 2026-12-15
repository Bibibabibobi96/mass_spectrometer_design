"""Scaling for the project frame and manufactured MR profiles."""
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq


@dataclass(frozen=True)
class StripeEdge:
    """Parametric edge in local (slow y, fast z) coordinates, in metres."""

    knots: tuple[float, ...]
    points_m: tuple[tuple[float, float], ...]
    order: int

    def scaled(self, factor: float):
        return StripeEdge(self.knots, tuple(tuple(factor * x for x in point)
                                          for point in self.points_m), self.order)

    def z_m(self, y_m: float) -> float:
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
    ratio = float(value)
    if not isfinite(ratio) or ratio <= 0:
        raise ValueError("space scale must be finite and positive")
    return ratio


def scale_points(positions_m, *, factor: float, origin_m=(0., 0., 0.)):
    origin = np.asarray(origin_m, dtype=np.float64)
    positions = np.asarray(positions_m, dtype=np.float64)
    if origin.shape != (3,) or not positions.ndim or positions.shape[-1] != 3:
        raise ValueError("expected XYZ coordinates")
    if not np.isfinite(positions).all() or not np.isfinite(origin).all():
        raise ValueError("expected finite XYZ coordinates")
    return origin + _scale(factor) * (positions - origin)


def scale_polynomial(coefficients, *, factor: float):
    """Scale a local graph z(y) with ascending coefficients in SI units."""
    ratio = _scale(factor)
    return tuple(value * ratio ** (1 - degree) for degree, value in enumerate(coefficients))


def from_physical_model(model) -> MRGeometry:
    """Read the explicit geometry fields of the frozen MR input at the SI boundary."""
    frame = model["coordinate_system"]["frame_id"]
    mirror = model["mirror"]
    stripe = model["dual_stripe"]["theory_profile"]
    edges = tuple(
        StripeEdge(tuple(edge["knots"]),
                   tuple(tuple(x * 1e-3 for x in row) for row in edge["control_points_yz_mm"]),
                   edge["order"])
        for band in ("set_1", "set_2")
        for edge in (stripe[band]["lower_edge"], stripe[band]["upper_edge"])
        if edge["basis"] == "cubic_bspline"
    )
    return MRGeometry(
        frame, 1.0, (0., 0., 0.),
        1e-3 * mirror["length_y_mm"], 1e-3 * mirror["half_separation_mm"],
        1e-3 * mirror["outer_width_x_mm"], 1e-3 * mirror["beam_slot"]["length_y_mm"],
        1e-3 * mirror["beam_slot_width_mm"],
        tuple(value * 1e-3 for value in mirror["electrode_thicknesses_mm"]),
        tuple(value * 1e-3 for value in mirror["inter_electrode_gaps_mm"]),
        1e-3 * model["dual_stripe_l0"]["manufactured_design_abs_drift_length_L_mm"], edges,
        1e-3 * stripe["set_1"]["upper_edge"]["z_mm"],
    )
