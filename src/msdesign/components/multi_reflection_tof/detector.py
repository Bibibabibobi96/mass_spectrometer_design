"""MR detector arrival slope using matched release identities."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class DetectorMeasurement:
    slope_s_m: float
    particle_ids: tuple[int, ...]
    status: str


def detector_focus(source, arrivals, *, collision_ids, reference_ids, coverage_complete: bool,
                   focus_axis=2, maximum_abs_slope_s_m: float | None = None):
    """Fit TOF against birth coordinate for the declared symmetric triplet.

    The caller selects the detector effective face and direction. Detector
    collision IDs must separately come from the corresponding native terminal.
    """
    if not coverage_complete:
        raise ValueError("detector observations are incomplete")
    ids = tuple(reference_ids)
    if len(ids) != 3 or len(set(ids)) != 3 or set(ids) - set(collision_ids):
        raise ValueError("detector needs three distinct declared physical hits")
    birth_index = {int(pid): i for i, pid in enumerate(source.particle_id)}
    hit_index = {}
    for pid, time in arrivals:
        if pid in ids:
            if pid in hit_index:
                raise ValueError("detector needs a unique selected arrival per reference particle")
            hit_index[pid] = time
    if set(ids) - birth_index.keys() or set(ids) != hit_index.keys():
        raise ValueError("detector triplet cannot be matched to the mother population")
    indices = [birth_index[pid] for pid in ids]
    x = source.position_m[indices, focus_axis]
    order = np.argsort(x)
    sorted_x = x[order]
    spans = np.diff(sorted_x)
    if min(spans) <= 0 or not np.isclose(*spans, rtol=1e-10, atol=0):
        raise ValueError("detector test requires a symmetric reference triplet")
    tof = np.asarray([hit_index[pid] for pid in ids]) - source.time_s[indices]
    if not np.isfinite(tof).all() or np.any(tof <= 0):
        raise ValueError("detector flight intervals must be finite and positive")
    slope = float((tof[order[-1]] - tof[order[0]]) / (sorted_x[-1] - sorted_x[0]))
    status = "measured"
    if maximum_abs_slope_s_m is not None:
        if not isfinite(maximum_abs_slope_s_m) or maximum_abs_slope_s_m <= 0:
            raise ValueError("invalid detector slope tolerance")
        status = "qualified" if abs(slope) <= maximum_abs_slope_s_m else "outside_tolerance"
    return DetectorMeasurement(slope, ids, status)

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
