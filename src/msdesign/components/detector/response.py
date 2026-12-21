"""Detector evidence and linear response to identified terminal contacts."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from ...analysis.acceptance import Outcomes
from ...particles.release import ids
from ...physics.quantities import array64, immutable, real64, vector
from ...tracing.crossings import sampled_crossings
from ...tracing.terminal import State, StopReason, boundary_key


def incident_crossing(track, *, plane, after_time_s=-np.inf):
    """First inward crossing through the declared finite aperture."""
    if plane.radius_m is None and plane.half_widths_m is None:
        raise ValueError("Detector entrance requires finite aperture")
    for time, point, velocity, sign in sampled_crossings(track, plane):
        if time > after_time_s and sign < 0:
            return State(time, point, velocity)
    raise ValueError("no inward detector incident aperture crossing")


class DetectorResponse(NamedTuple):
    contacts: Outcomes
    hit_s: np.ndarray
    registered_s: np.ndarray
    in_gate: np.ndarray
    expected_weight: np.ndarray
    live_fraction: float


def contact_response(observation, *, target, hits, efficiency, delay_s, jitter_s, window_s, gates_s):
    """Expected response, in passed-ID order. Gating applies to the delayed timestamp.

    Supply constants or mappings by confirmed contact ID. Jitter is a realized offset,
    not a width. None for gates means live throughout the acquisition window.
    """
    target = boundary_key(target)
    accepted = hits.passed_ids
    source = observation.source
    source.require_same_births(hits.source)
    rows = source.rows_for(accepted, coverage="subset")
    times = []
    for i in rows:
        end = observation.ends[i]
        if (not end.complete or end.reason is not StopReason.CONTACT
                or end.boundary is None or end.boundary.target != target):
            raise ValueError("Selected IDs require confirmed terminal contact on the target")
        times.append(end.boundary.time_s)
    hit = array64(times)

    def column(value):
        if not isinstance(value, Mapping):
            return real64(value)
        if set(ids(value)) != set(accepted):
            raise ValueError("Specify a response for exactly the confirmed IDs")
        return array64([value[i] for i in accepted])

    probability, delay, offsets = map(column, (efficiency, delay_s, jitter_s))
    if np.any((probability < 0) | (probability > 1)) or np.any(delay < 0) or np.any(delay+offsets < 0):
        raise ValueError("Specify probabilities and causal detector delays")
    registered = array64(hit + (delay+offsets))
    start, stop = vector(window_s, 2)
    if stop <= start:
        raise ValueError("Specify a positive acquisition duration")
    gates = [(start, stop)] if gates_s is None else gates_s
    live = np.zeros(len(rows), dtype=bool)
    duration, previous = 0., start
    for gate in gates:
        a, b = vector(gate, 2)
        if not previous <= a < b <= stop:
            raise ValueError("Require disjoint ordered gates within acquisition")
        live |= (a <= registered) & (registered < b)
        duration += b-a
        previous = b
    expected = source.weight[rows]*probability*live
    return DetectorResponse(hits, immutable(hit), immutable(registered),
                            immutable(live.view(np.uint8)).view(bool), immutable(expected),
                            duration/(stop-start))
