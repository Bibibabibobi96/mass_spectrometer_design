"""MR detector arrival slope using matched release identities."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ...geometry.placement import unit_vector
from ...tracing.crossings import sampled_crossings, track_columns
from ...tracing.terminal import TerminalReason


@dataclass(frozen=True)
class DetectorMeasurement:
    slope_s_m: float
    particle_ids: tuple[int, ...]
    status: str


def detector_focus(arrivals, *, collision_ids, reference_ids,
                   birth_axis, maximum_abs_slope_s_m: float | None = None):
    """Fit TOF against birth coordinate for the declared symmetric triplet.

    The caller selects the detector effective face and direction. Detector
    collision IDs must separately come from the corresponding native terminal.
    """
    arrivals.require_recorded_window()
    source = arrivals.source
    indices = source.rows_for(reference_ids, coverage="subset")
    hits = source.rows_for(collision_ids, coverage="subset")
    if len(indices) != 3 or not np.isin(indices, hits).all():
        raise ValueError("detector needs three distinct declared physical hits")
    if any(arrivals.terminal_reason[i] != TerminalReason.COLLISION for i in hits):
        raise ValueError("探测器命中 ID 与同一试次的终态不符")
    selected = arrivals.event_mask()
    events = []
    for row in indices:
        found = np.flatnonzero(selected & (arrivals.parent_rows == row))
        if len(found) != 1:
            raise ValueError("detector needs a unique selected arrival per reference particle")
        events.append(found[0])
    axis = unit_vector(birth_axis)
    offsets = source.position_m[indices] - source.position_m[indices[0]]
    x = offsets @ axis
    if np.any(np.linalg.norm(offsets - np.outer(x, axis), axis=1) > 1e-15):
        raise ValueError("参考粒子偏离声明的出生轴")
    order = np.argsort(x)
    sorted_x = x[order]
    spans = np.diff(sorted_x)
    if min(spans) <= 0 or not np.isclose(*spans, rtol=1e-10, atol=0):
        raise ValueError("detector test requires a symmetric reference triplet")
    tof = arrivals.time_s[events] - source.time_s[indices]
    if not np.isfinite(tof).all() or np.any(tof <= 0):
        raise ValueError("detector flight intervals must be finite and positive")
    slope = float((tof[order[-1]] - tof[order[0]]) / (sorted_x[-1] - sorted_x[0]))
    status = "measured"
    if maximum_abs_slope_s_m is not None:
        if not isfinite(maximum_abs_slope_s_m) or maximum_abs_slope_s_m <= 0:
            raise ValueError("invalid detector slope tolerance")
        status = "qualified" if abs(slope) <= maximum_abs_slope_s_m else "outside_tolerance"
    return DetectorMeasurement(slope, tuple(source.particle_id[indices].tolist()), status)

@dataclass(frozen=True)
class DetectorIncident:
    time_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]


def incident_crossing(time_s, position_m, velocity_m_s, *, plane, after_time_s=-np.inf, coverage_complete=True):
    """First inward crossing through the declared finite aperture."""
    t, pos, vel = track_columns(time_s, position_m, velocity_m_s, coverage_complete=coverage_complete)
    if plane.radius_m is None and plane.half_widths_m is None:
        raise ValueError("探测器入射面须有有限孔径")
    for time, point, velocity, sign in sampled_crossings(t, pos, vel, plane):
        if time > after_time_s and sign < 0:
            return DetectorIncident(float(time), tuple(map(float, point)), tuple(map(float, velocity)))
    raise ValueError("no inward detector incident aperture crossing")
