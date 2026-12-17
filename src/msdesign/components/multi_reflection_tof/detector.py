"""MR detector arrival slope using matched release identities."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ...geometry.placement import unit_vector
from ...physics.quantities import real64
from ...tracing.crossings import sampled_crossings
from ...tracing.terminal import State, StopReason


@dataclass(frozen=True)
class DetectorMeasurement:
    slope_s_m: float
    particle_ids: tuple[int, ...]
    status: str


def detector_focus(arrivals, *, offset_m, reference_ids,
                   birth_axis, maximum_abs_slope_s_m: float | None = None):
    """Fit TOF against birth coordinate for the declared symmetric triplet.

    The effective plane and the physical face are separated along the inward normal.
    """
    arrivals.require_recorded_window()
    source = arrivals.source
    indices = source.rows_for(reference_ids, coverage="subset")
    offset_m = real64(offset_m)
    if len(indices) != 3 or offset_m < 0:
        raise ValueError("detector needs three distinct declared references and a nonnegative offset")
    selected = arrivals.event_mask()
    events = []
    for row in indices:
        found = np.flatnonzero(selected & (arrivals.parent_rows == row))
        if len(found) != 1:
            raise ValueError("detector needs a unique selected arrival per reference particle")
        event = found[0]
        plane = arrivals.planes[arrivals.plane_index[event]]
        end = arrivals.ends[row]
        if plane.radius_m is None and plane.half_widths_m is None:
            raise ValueError("探测器入射面须有有限孔径")
        if (arrivals.direction[event] != -1 or end.reason is not StopReason.CONTACT
                or end.last is None or end.last.time_s != end.stop_s or end.last.time_s < arrivals.time_s[event]
                or not plane.in_aperture(end.last.position_m)
                or abs(plane.signed_distance_m(end.last.position_m)+offset_m) >= 1e-8):
            raise ValueError("探测器入射与同一试次的实体接触终态不符")
        events.append(event)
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


def incident_crossing(track, *, plane, after_time_s=-np.inf):
    """First inward crossing through the declared finite aperture."""
    if plane.radius_m is None and plane.half_widths_m is None:
        raise ValueError("探测器入射面须有有限孔径")
    for time, point, velocity, sign in sampled_crossings(track, plane):
        if time > after_time_s and sign < 0:
            return State(time, point, velocity)
    raise ValueError("no inward detector incident aperture crossing")
