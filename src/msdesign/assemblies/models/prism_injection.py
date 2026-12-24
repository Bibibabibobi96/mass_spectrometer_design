"""Signed, ordered events and response coordinates for two installed prisms."""
from dataclasses import dataclass
from math import atan2

import numpy as np

from ...analysis.beam.passage import event_delays
from ...analysis.sensitivity import fit_response
from ...fields.response import endpoint_weights
from ...geometry.placement import unit_vector
from ...physics.quantities import integer, real64, vector
from ...tracing.crossings import linear_transitions, sampled_crossings


INJECTION_METRICS = ("incidence_angles", "energy_spread", "time_width", "acceptance")
DRIFT_METRICS = ("fast_velocity", "slow_velocity", "entry_angle", "drift")

HANDOFF_METHOD = "first-bounded-reversals-v2"


def forward_angle_rad(vy_m_s: float, vz_m_s: float) -> float:
    """Signed orientation at an outward, positive-z reference crossing."""
    vy_m_s, vz_m_s = real64(vy_m_s), real64(vz_m_s)
    if vz_m_s <= 0:
        raise ValueError("prism reference requires positive finite axial velocity")
    return atan2(vy_m_s, vz_m_s)


def time_front(arrivals, *, tangent, origin_s):
    """Conditional delay versus one or both specified in-plane directions, in s/m."""
    plane, _, crossing = arrivals.event_scope()
    axes = np.array([unit_vector(axis) for axis in tangent])
    if (crossing is None or not 1 <= len(axes) <= 2 or np.any(abs(axes @ plane.normal) > 1e-12)
            or not np.allclose(axes @ axes.T, np.eye(len(axes)), rtol=0., atol=1e-12)):
        raise ValueError("Select one crossing and orthonormal in-plane directions")
    delay = event_delays(arrivals, origin_s=origin_s)
    position = (arrivals.position_m-plane.center_m) @ axes.T
    return fit_response(np.column_stack((np.ones(len(delay)), position)), delay[:, None],
                        weights=arrivals.source.weight[arrivals.parent_rows])


def prism_response_weights(voltages_v, *, reference_charge_state, channels, baseline_v, endpoints_v):
    """Steady responses in path order P1, P2, independent of software electrode numbering."""
    axes = tuple(channels)
    pair = vector(voltages_v, 2)
    charge = integer(reference_charge_state)
    if charge == 0 or pair[0]*charge <= 0 or pair[1]*charge >= 0:
        raise ValueError("Prism electrode polarity disagrees with the reference ion")
    if (len(axes) != 2 or len(set(axes)) != 2 or set(endpoints_v) != set(axes)
            or not set(axes) <= baseline_v.keys()):
        raise ValueError("Response basis must cover both installed prism electrodes")
    ordered = {k: endpoints_v[k] for k in axes}
    return endpoint_weights(baseline_v, ordered, dict(zip(axes, pair, strict=True)))


@dataclass(frozen=True)
class PrismHandoff:
    stage: str
    time_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    turn_time_s: float | None = None
    turn_y_m: float | None = None
    angle_rad: float | None = None


def measure_prism_handoff(track, *, first_prism_exit,
                          negative_mirror_entrance, negative_mirror_bounds_z_m, second_prism_entry,
                          stage="first_prism", second_entry_y_m=None, p2_reference=None, p2_aperture_xy_m=None,
                          positive_mirror_bounds_z_m=None):
    """Use ordered signed crossings of a centre-track at surveyed MR planes."""
    _, _, v = track.continuous_columns()

    def crossing(plane, direction, after, aperture=None):
        for time, point, velocity, _ in sampled_crossings(track, plane):
            if time <= after or direction * velocity[2] <= 0:
                continue
            if aperture is not None and not all(lo <= x <= hi for x, (lo, hi) in zip(point[:2], aperture, strict=True)):
                break
            return float(time), tuple(map(float, point)), tuple(map(float, velocity))
        raise ValueError("required signed prism crossing is absent")

    exit_first = crossing(first_prism_exit, -1, -np.inf)
    enter_mirror = crossing(negative_mirror_entrance, -1, exit_first[0])
    leave_mirror = crossing(negative_mirror_entrance, 1, enter_mirror[0])
    lo, hi = vector(negative_mirror_bounds_z_m, 2)
    reversals = iter(linear_transitions(track, v[:, 2]))
    turn = next((row for row in reversals if row[0] > exit_first[0]), None)
    if (turn is None or not enter_mirror[0] < turn[0] < leave_mirror[0] or turn[3] != 1
            or not lo <= turn[1][2] <= hi < 0):
        raise ValueError("Missing or misplaced negative mirror reversal")
    entry_aperture = None if second_entry_y_m is None else ((-np.inf, np.inf), second_entry_y_m)
    enter_second = crossing(second_prism_entry, 1, leave_mirror[0], aperture=entry_aperture)
    following = next(reversals, None)
    if following is not None and following[0] <= enter_second[0]:
        raise ValueError("Extra reversal before the second prism")
    if stage == "first_prism":
        return PrismHandoff(stage, *enter_second)
    if stage != "second_prism" or p2_reference is None or positive_mirror_bounds_z_m is None:
        raise ValueError("second prism requires reference and positive mirror geometry")
    reference = crossing(p2_reference, 1, enter_second[0], aperture=p2_aperture_xy_m)
    lo, hi = vector(positive_mirror_bounds_z_m, 2)
    if following is not None:
        time, point, _, sign = following
        if sign < 0 and time > reference[0] and 0 < lo <= point[2] <= hi:
            return PrismHandoff(stage, *reference, float(time), float(point[1]),
                                forward_angle_rad(reference[2][1], reference[2][2]))
    raise ValueError("positive mirror turn is absent after the P2 reference crossing")
