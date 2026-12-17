"""MR detector arrival slope using matched release identities."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ...tracing.terminal import TerminalReason


@dataclass(frozen=True)
class DetectorMeasurement:
    slope_s_m: float
    particle_ids: tuple[int, ...]
    status: str


def detector_focus(arrivals, *, collision_ids, reference_ids,
                   focus_axis=2, maximum_abs_slope_s_m: float | None = None):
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
    x = source.position_m[indices, focus_axis]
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


def incident_crossing(time_s, position_m, velocity_m_s, *, plane_z_m,
                      aperture_x_m, aperture_y_m, after_time_s=-np.inf, coverage_complete=True):
    """First inward finite-aperture crossing of a +z-oriented reference plane."""
    t, pos, vel = (np.asarray(column, dtype=float) for column in (time_s, position_m, velocity_m_s))
    if (t.ndim != 1 or len(t) < 2 or pos.shape != (len(t), 3) or vel.shape != pos.shape
            or not np.isfinite(t).all() or not np.all(np.diff(t) > 0) or not coverage_complete
            or not isfinite(plane_z_m) or not np.isfinite(pos).all() or not np.isfinite(vel).all()
            or np.isnan(after_time_s)):
        raise ValueError("detector incident crossing requires a complete ordered track")
    if any(len(bounds) != 2 or not all(map(isfinite, bounds)) or bounds[0] >= bounds[1]
           for bounds in (aperture_x_m, aperture_y_m)):
        raise ValueError("detector incident aperture must be a nonempty finite rectangle")
    z = pos[:, 2] - plane_z_m
    for i in np.flatnonzero((z[:-1] > 0) & (z[1:] <= 0)):
        if z[i + 1] == 0 and (i + 2 == len(z) or z[i + 2] >= 0):
            continue
        fraction = z[i] / (z[i] - z[i + 1])
        time = t[i] + fraction * (t[i + 1] - t[i])
        point = pos[i] + fraction * (pos[i + 1] - pos[i])
        velocity = vel[i] + fraction * (vel[i + 1] - vel[i])
        if (time > after_time_s and velocity[2] < 0 and aperture_x_m[0] <= point[0] <= aperture_x_m[1]
                and aperture_y_m[0] <= point[1] <= aperture_y_m[1]):
            return DetectorIncident(float(time), tuple(map(float, point)), tuple(map(float, velocity)))
    raise ValueError("no inward detector incident aperture crossing")
