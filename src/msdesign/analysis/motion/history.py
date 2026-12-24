"""Compare visits, actual stops and branches of two recorded motions."""

from typing import NamedTuple

import numpy as np

from ...physics.quantities import array64, immutable
from ...tracing.terminal import StopReason, TrackEnd
from ..uncertainty import refinement


def event_sequence(obs):
    """Canonical row order and event keys within one recording, without claiming physical equivalence."""
    obs.require_recorded_window()
    keys = [(pid, obs.planes[p].key, d, k)
            for pid, p, d, k in zip(obs.particle_id, obs.plane_index, obs.direction, obs.crossing, strict=True)]
    indices = sorted(range(len(keys)), key=lambda i: (obs.particle_id[i], obs.time_s[i], keys[i]))
    return indices, [keys[i] for i in indices]


class VisitChanges(NamedTuple):
    """Keep the original order up to the first unmatched visit. End of data is not loss."""
    keys: tuple
    next_reference: object | None
    next_candidate: object | None
    difference: np.ndarray
    increments: np.ndarray


def visit_changes(reference, candidate, *, reference_keys, candidate_keys):
    """Compare one ordered branch, including the initial offset, without skipping a visit."""
    x, y = array64(reference), array64(candidate)
    a, b = tuple(reference_keys), tuple(candidate_keys)
    if (not x.ndim or not y.ndim or x.shape[1:] != y.shape[1:]
            or any(len(keys) != len(values) or len(set(keys)) != len(keys) or None in keys
                   for keys, values in ((a, x), (b, y)))):
        raise ValueError("Require one distinct physical key per visit, including direction and ordinal")
    n = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
    delta = immutable(y[:n]-x[:n])
    return VisitChanges(a[:n], a[n] if n < len(a) else None, b[n] if n < len(b) else None,
                        delta, immutable(np.diff(delta, axis=0)))


def require_same_path(observations):
    """Check complete observable branches. Return the matching event rows for each recording."""
    return [order for order, _ in _aligned_paths(observations)]


def _aligned_paths(observations):
    def path(obs):
        if not obs.covers(obs.planes) or not obs.complete:
            raise ValueError("Branch comparison requires full observations before filtering")
        order, events = event_sequence(obs) if obs.planes else ([], [])
        last_crossing = {obs.particle_id[i]: obs.time_s[i] for i in order}
        ends = {}
        for end in obs.ends:
            hit = end.boundary
            reason = end.reason
            if (reason in (StopReason.UNKNOWN, StopReason.SOLVER_FAILURE)
                    or hit is not None and hit.target is None
                    or reason in (StopReason.CONTACT, StopReason.DOMAIN_EXIT) and (hit is None or hit.reflected)
                    or reason in (StopReason.DURATION, StopReason.PLANE) and end.stop_s is None
                    or reason is StopReason.PLANE and last_crossing.get(end.particle_id) != end.stop_s):
                raise ValueError(f"Ambiguous branch for particle {end.particle_id} ({reason})")
            cutoff = end.stop_s if reason is StopReason.DURATION else None
            ends[end.particle_id] = (reason, end.status, end.loss, cutoff,
                                     None if hit is None else (hit.kind, hit.target, hit.reflected))
        # A tie in one run and a strict order in another are different observations.
        ties = [obs.time_s[i] == obs.time_s[j] and obs.particle_id[i] == obs.particle_id[j]
                for i, j in zip(order, order[1:])]
        return order, ({p.key: p for p in obs.planes}, set(obs.directions), events, ties, ends)

    first, *others = observations
    order, expected = path(first)
    yield order, None
    for other in others:
        rows = other.source.matching_rows(first.source)
        order, observed = path(other)
        if observed != expected:
            raise ValueError("Coverage, membership, event order or branch changed")
        yield order, rows


def flight_refinement(step_sizes, values, *, observations, resolution=0.):
    """Compare step sizes only after validating the complete physical branch at every level."""
    records = tuple(observations)
    if len(records) != len(step_sizes):
        raise ValueError("Each resolution requires complete observations")
    require_same_path(records)
    return refinement(step_sizes, values, resolution=resolution)


class FlightChanges(NamedTuple):
    crossing_time_s: np.ndarray
    stop_time_s: np.ndarray
    stop_distance_m: np.ndarray


def flight_changes(left, right):
    """Right minus left in left event and birth order. Compare only observed stops."""
    (a, _), (b, rows) = _aligned_paths((left, right))
    if not a:
        raise ValueError("No common crossing for time difference")
    if any(e.last is None or e.last.time_s != e.stop_s for obs in (left, right) for e in obs.ends):
        raise ValueError("Expected state at actual stop time")
    dt = np.empty(len(a))
    dt[a] = right.time_s[b] - left.time_s[a]
    other = [right.ends[i] for i in rows]
    stops = [y.stop_s-x.stop_s for x, y in zip(left.ends, other, strict=True)]
    delta = np.subtract([e.last.position_m for e in other], [e.last.position_m for e in left.ends])
    return FlightChanges(immutable(dt), immutable(np.asarray(stops)), immutable(np.linalg.norm(delta, axis=1)))


class StopPair(NamedTuple):
    particle_id: int
    left: TrackEnd
    right: TrackEnd
    delta_time_s: float | None
    distance_m: float | None


def same_contact(x, y):
    """Only a measured stop on the same physical body. Electrical grouping is irrelevant."""
    return (x.complete and y.complete and x.reason == y.reason == StopReason.CONTACT
            and x.boundary is not None and y.boundary is not None and x.boundary.target is not None
            and x.boundary.target == y.boundary.target and x.boundary.kind == y.boundary.kind
            and all(e.stop_s == e.boundary.time_s and e.last and e.last.time_s == e.stop_s
                    for e in (x, y)))


def compare_stops(left, right):
    """Keep the original denominator. Only compare co-identified contacts at observed stops."""
    rows = right.source.matching_rows(left.source)
    pairs = []
    for x, row in zip(left.ends, rows, strict=True):
        y = right.ends[row]
        dt = distance = None
        if same_contact(x, y):
            dt = y.stop_s-x.stop_s
            distance = float(np.linalg.norm(np.subtract(y.last.position_m, x.last.position_m)))
        pairs.append(StopPair(x.particle_id, x, y, dt, distance))
    return tuple(pairs)
