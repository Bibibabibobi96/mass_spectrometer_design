"""MR detector arrival slope using matched release identities."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ...analysis.beam.acceptance import Outcomes
from ...analysis.beam.passage import time_origins
from ...analysis.detection.incidents import Incidents, on_face
from ...analysis.statistics import Moments, moments
from ...fields.timing import Action, Control, Timing, Trigger
from ...geometry.placement import unit_vector
from ...physics.quantities import immutable, real64
from ...tracing.terminal import StopReason


def return_control(observation, *, reference_id, plane, direction, crossing, through_s,
                   channel, latency_s, delay_s):
    """First causal decision at the nth directed return of the specified reference ion."""
    until = real64(through_s)
    latency, delay = Timing(delay_s=latency_s), Timing(delay_s=delay_s)
    end = observation.end_for(reference_id)
    if not end.complete or end.reason in (StopReason.UNKNOWN, StopReason.SOLVER_FAILURE):
        raise ValueError("Incomplete reference ion return record")
    selected = observation.select(plane=plane, direction=direction, crossing=crossing)
    times = selected.time_s[selected.particle_id == reference_id]
    if not len(times) or times[0] > until:
        if end.stop_s is None or end.stop_s < until and end.reason in (StopReason.DURATION, StopReason.PLANE):
            raise ValueError("Record does not cover return window")
        return None
    t = times[0]
    command = latency.after(t)
    return Control(Trigger("causal", t, command), (Action(channel, command, delay.after(command)),))


@dataclass(frozen=True)
class DetectorMeasurement:
    slope_s_m: float
    particle_ids: tuple[int, ...]
    status: str


@dataclass(frozen=True, eq=False)
class ReturnBeam:
    outcomes: Outcomes
    particle_ids: np.ndarray
    weights: np.ndarray
    entrance_s: np.ndarray
    impact_s: np.ndarray
    timing: Moments | None


def return_beam(events: Incidents, *, origin_s):
    """One physical return, with both delays derived from the same motion."""
    if events.entrance_rows is None or events.crossing is None:
        raise ValueError("Specify a contact after a numbered return")
    rows = events.parent_rows
    weights = immutable(events.source.weight[rows])
    origins = time_origins(events.source, origin_s)[rows]
    entrance = events.observation.time_s[events.entrance_rows] - origins
    if np.any(entrance < 0):
        raise ValueError("Return predates origin")
    impact = events.time_s - origins
    timing = moments(np.column_stack((entrance, impact)), weights=weights) if weights.any() else None
    return ReturnBeam(events.outcomes, immutable(events.particle_id), weights,
                      immutable(entrance), immutable(impact), timing)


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
    plane, direction, _ = arrivals.event_scope()
    if plane.radius_m is None and plane.half_widths_m is None:
        raise ValueError("Detector entrance requires finite aperture")
    events = []
    for row in indices:
        found = np.flatnonzero(arrivals.parent_rows == row)
        if len(found) != 1:
            raise ValueError("detector needs a unique selected arrival per reference particle")
        event = found[0]
        end = arrivals.ends[row]
        if (direction != -1 or end.reason is not StopReason.CONTACT
                or not on_face(end, plane, offset_m, 1e-8) or end.last.time_s < arrivals.time_s[event]):
            raise ValueError("Detector entrance differs from same-trial solid contact")
        events.append(event)
    axis = unit_vector(birth_axis)
    offsets = source.position_m[indices] - source.position_m[indices[0]]
    x = offsets @ axis
    if np.any(np.linalg.norm(offsets - np.outer(x, axis), axis=1) > 1e-15):
        raise ValueError("Reference particle off declared birth axis")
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
