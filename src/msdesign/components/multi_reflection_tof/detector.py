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
