"""MR detector arrival slope using matched release identities."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ...analysis.acceptance import Outcomes
from ...analysis.beam import contact_outcomes, event_delays
from ...analysis.statistics import Moments, moments
from ...fields.timing import Action, Control, Timing, Trigger
from ...geometry.placement import unit_vector
from ...physics.quantities import immutable, integer, real64, vector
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


def _on_face(end, plane, offset_m, tolerance_m):
    return (end.last is not None and end.last.time_s == end.stop_s
            and plane.in_aperture(end.last.position_m)
            and abs(plane.signed_distance_m(end.last.position_m)+offset_m) <= tolerance_m)


def detector_outcomes(observation, *, plane, crossing, target, offset_m, depth_atol_m, gate_s):
    """An inward return followed by a resolved contact on the active face during a closed gate."""
    if observation.selected_crossing is not None or set(observation.directions) != {-1, 1}:
        raise ValueError("Return branch requires complete two-way observations")
    observation.require_recorded_window()
    inward = observation.select(plane=plane, direction=-1, crossing=integer(crossing))
    face, _, _ = inward.event_scope()
    offset, tolerance = real64(offset_m), real64(depth_atol_m)
    start, stop = vector(gate_s, 2)
    if (face.radius_m is None and face.half_widths_m is None or min(tolerance, offset) < 0
            or stop < start):
        raise ValueError("Specify finite aperture, active depth, tolerance and detection window")
    contact = contact_outcomes(observation, target=target)
    last = np.full(len(observation.ends), -np.inf)
    on_plane = observation.plane_index == inward.selected_plane
    np.maximum.at(last, observation.parent_rows[on_plane], observation.time_s[on_plane])
    times = np.full_like(last, np.nan)
    times[inward.parent_rows] = inward.time_s
    passed, failed, missing = [], contact.failed_ids.tolist(), contact.missing_ids.tolist()
    for i in observation.source.rows_for(contact.passed_ids, coverage="subset"):
        end = observation.ends[i]
        if times[i] != last[i] or not start <= end.stop_s <= stop:
            group = failed
        elif end.last is None or end.last.time_s != end.stop_s:
            group = missing
        else:
            group = passed if _on_face(end, face, offset, tolerance) else failed
        group.append(end.particle_id)
    pending = []
    for i in observation.source.rows_for(contact.pending_ids, coverage="subset"):
        end = observation.ends[i]
        group = failed if end.stop_s is not None and end.stop_s > stop else pending
        group.append(end.particle_id)
    return Outcomes(source=observation.source, origin=observation.origin, passed_ids=passed, failed_ids=failed,
                    missing_ids=missing, pending_ids=pending)


@dataclass(frozen=True, eq=False)
class ReturnBeam:
    outcomes: Outcomes
    particle_ids: np.ndarray
    weights: np.ndarray
    entrance_s: np.ndarray
    impact_s: np.ndarray
    timing: Moments | None


def return_beam(observation, *, origin_s, plane, crossing, target, offset_m, depth_atol_m, gate_s):
    """One branch. Preserve the denominator and distinguish entrance from actual impact."""
    observation.source.require_population()
    outcomes = detector_outcomes(observation, plane=plane, crossing=crossing, target=target,
                                 offset_m=offset_m, depth_atol_m=depth_atol_m, gate_s=gate_s)
    inward = observation.select(plane=plane, direction=-1, crossing=crossing)
    selected = np.isin(inward.particle_id, outcomes.passed_ids)
    rows = inward.parent_rows[selected]
    weights = immutable(observation.source.weight[rows])
    entrance = event_delays(inward, origin_s=origin_s)[selected]
    end = np.array([observation.ends[i].stop_s for i in rows])
    impact = entrance+(end-inward.time_s[selected])
    timing = moments(np.column_stack((entrance, impact)), weights=weights) if weights.any() else None
    return ReturnBeam(outcomes, immutable(inward.particle_id[selected]), weights,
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
                or not _on_face(end, plane, offset_m, 1e-8) or end.last.time_s < arrivals.time_s[event]):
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
