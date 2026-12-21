"""Signed, ordered events and response coordinates for two installed prisms."""
from dataclasses import dataclass
from math import atan2

import numpy as np

from ...fields.response import endpoint_weights
from ...physics.quantities import integer, real64, vector
from ...tracing.crossings import linear_transitions, sampled_crossings


def forward_angle_rad(vy_m_s: float, vz_m_s: float) -> float:
    """Signed orientation at an outward, positive-z reference crossing."""
    vy_m_s, vz_m_s = real64(vy_m_s), real64(vz_m_s)
    if vz_m_s <= 0:
        raise ValueError("prism reference requires positive finite axial velocity")
    return atan2(vy_m_s, vz_m_s)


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
                          negative_mirror_entrance, second_prism_entry,
                          stage="first_prism", second_entry_y_m=None, p2_reference=None, p2_aperture_xy_m=None,
                          positive_mirror_bounds_z_m=None):
    """Use ordered signed crossings of a centre-track at surveyed MR planes."""
    _, _, v = track.continuous_columns()

    def crossing(plane, direction, after, aperture=None):
        for time, point, velocity, _ in sampled_crossings(track, plane):
            if time <= after or direction * velocity[2] <= 0:
                continue
            if aperture is None or all(lo <= x <= hi for x, (lo, hi) in zip(point[:2], aperture, strict=True)):
                return float(time), tuple(map(float, point)), tuple(map(float, velocity))
        raise ValueError("required signed prism crossing is absent")

    exit_first = crossing(first_prism_exit, -1, -np.inf)
    enter_mirror = crossing(negative_mirror_entrance, -1, exit_first[0])
    leave_mirror = crossing(negative_mirror_entrance, 1, enter_mirror[0])
    entry_aperture = None if second_entry_y_m is None else ((-np.inf, np.inf), second_entry_y_m)
    enter_second = crossing(second_prism_entry, 1, leave_mirror[0], aperture=entry_aperture)
    if stage == "first_prism":
        return PrismHandoff(stage, *enter_second)
    if stage != "second_prism" or p2_reference is None or positive_mirror_bounds_z_m is None:
        raise ValueError("second prism requires reference and positive mirror geometry")
    reference = crossing(p2_reference, 1, enter_second[0], aperture=p2_aperture_xy_m)
    lo, hi = positive_mirror_bounds_z_m
    for time, point, _, sign in linear_transitions(track, v[:, 2]):
        if sign < 0 and time > reference[0] and lo <= point[2] <= hi:
            return PrismHandoff(stage, *reference, float(time), float(point[1]),
                                forward_angle_rad(reference[2][1], reference[2][2]))
    raise ValueError("positive mirror turn is absent after the P2 reference crossing")
