"""Scaling for the project frame and manufactured MR profiles."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ...geometry.curves import BSplineCurve
from ...geometry.placement import scale_factor, scale_points
from ...physics.quantities import integer, real64, vector


def _stripe_z_m(edge, y_m):
    """Invert only the single-valued local y branch admitted by the MR design."""
    y_m = real64(y_m)
    low, high = sorted((edge.control_points_m[0][0], edge.control_points_m[-1][0]))
    endpoint_tolerance_m = 4e-12 * (high - low)
    if not low - endpoint_tolerance_m <= y_m <= high + endpoint_tolerance_m:
        raise ValueError("outside the manufactured stripe edge")
    y_m = min(high, max(low, y_m))
    parameter = brentq(lambda p: float(edge.position_m(p)[0]) - y_m,
                       *edge.parameter_range, xtol=1e-14)
    return float(edge.position_m(parameter)[1])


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
    set_1_lower: BSplineCurve
    set_1_upper_z_m: float
    set_2_lower: BSplineCurve
    set_2_upper: BSplineCurve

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
        if not thickness or min(thickness) <= 0 or any(gap < 0 for gap in gaps):
            raise ValueError("invalid mirror thicknesses or gaps")
        for edge in (self.set_1_lower, self.set_2_lower, self.set_2_upper):
            if not isinstance(edge, BSplineCurve) or len(edge.control_points_m[0]) != 2:
                raise ValueError("MR 条带边须使用局部 y、z 二维样条")
            dy = np.diff([p[0] for p in edge.control_points_m])
            if not (np.all(dy > 0) or np.all(dy < 0)):
                raise ValueError("当前条带反求要求控制点沿 y 严格同向，不能擅选分支")
        object.__setattr__(self, "mirror_thickness_m", thickness)
        object.__setattr__(self, "mirror_gaps_m", gaps)

    def scaled(self, factor: float):
        factor = scale_factor(factor)
        return MRGeometry(
            self.frame, self.scale * factor, self.origin_m,
            factor * self.mirror_length_y_m, factor * self.mirror_half_separation_m,
            factor * self.mirror_width_x_m, factor * self.mirror_slot_length_y_m,
            factor * self.mirror_slot_width_x_m,
            tuple(factor * length for length in self.mirror_thickness_m),
            tuple(factor * length for length in self.mirror_gaps_m),
            factor * self.drift_length_m,
            set_1_lower=self.set_1_lower.scaled(factor), set_1_upper_z_m=factor * self.set_1_upper_z_m,
            set_2_lower=self.set_2_lower.scaled(factor), set_2_upper=self.set_2_upper.scaled(factor),
        )

    def stripe_1_path_m(self, y_m):
        """Path through the positive and negative faces at a common bias."""
        return 2 * (self.set_1_upper_z_m - _stripe_z_m(self.set_1_lower, y_m))

    def stripe_2_path_m(self, y_m):
        return 2 * (_stripe_z_m(self.set_2_upper, y_m) - _stripe_z_m(self.set_2_lower, y_m))

    def points_m(self, positions_m, *, factor: float):
        return scale_points(positions_m, factor=factor, origin_m=self.origin_m)


def scale_polynomial(coefficients, *, factor: float):
    """Scale a local graph z(y) with ascending coefficients in SI units."""
    ratio = scale_factor(factor)
    return tuple(real64(value) * ratio ** (1 - degree) for degree, value in enumerate(coefficients))


def from_physical_model(model) -> MRGeometry:
    """Read the explicit geometry fields of the frozen MR input at the SI boundary."""
    def metres(mm):
        return real64(mm) * 1e-3

    frame = model["coordinate_system"]["frame_id"]
    mirror = model["mirror"]
    stripe = model["dual_stripe"]["theory_profile"]

    def curve(edge):
        if (edge["basis"] != "cubic_bspline" or integer(edge["order"]) != 4
                or "weights" in edge or edge.get("periodic", False)):
            raise ValueError("MR 此处需要非有理、非周期的三次 B 样条")
        return BSplineCurve(degree=3, knots=edge["knots"],
                            control_points_m=[tuple(map(metres, row)) for row in edge["control_points_yz_mm"]])

    first, second = stripe["set_1"], stripe["set_2"]
    if first["upper_edge"]["basis"] != "constant_z":
        raise ValueError("第一条带上边须为固定 z")
    return MRGeometry(
        frame, 1.0, (0., 0., 0.),
        metres(mirror["length_y_mm"]), metres(mirror["half_separation_mm"]),
        metres(mirror["outer_width_x_mm"]), metres(mirror["beam_slot"]["length_y_mm"]),
        metres(mirror["beam_slot_width_mm"]),
        tuple(map(metres, mirror["electrode_thicknesses_mm"])),
        tuple(map(metres, mirror["inter_electrode_gaps_mm"])),
        metres(model["dual_stripe_l0"]["manufactured_design_abs_drift_length_L_mm"]),
        set_1_lower=curve(first["lower_edge"]), set_1_upper_z_m=metres(first["upper_edge"]["z_mm"]),
        set_2_lower=curve(second["lower_edge"]), set_2_upper=curve(second["upper_edge"]),
    )
