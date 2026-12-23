"""Pair by identity, keeping full-population rates separate from paired residuals."""

from typing import NamedTuple

import numpy as np

from ..physics.kinematics import kinetic_energy_j
from ..physics.quantities import array64, immutable, real64, vector
from ..tracing.terminal import StopReason, TrackEnd
from .phase_space import ray_coordinates
from .statistics import Tally, moments, tally


class Membership(NamedTuple):
    population: Tally
    left: Tally
    right: Tally
    only_left_ids: np.ndarray
    only_right_ids: np.ndarray
    neither_ids: np.ndarray
    common_ids: np.ndarray
    weights: np.ndarray
    left_rows: np.ndarray
    right_rows: np.ndarray

    def difference(self, left, right):
        """Right minus left for common IDs. Values follow each selection's own order."""
        a, b = array64(left), array64(right)
        if (not a.ndim or not b.ndim or a.shape[1:] != b.shape[1:]
                or len(a) != self.left.count or len(b) != self.right.count):
            raise ValueError("Differences must align both selections")
        return b[self.right_rows] - a[self.left_rows]


def compare_members(source, *, left_ids, right_ids) -> Membership:
    """Two verified subsets of one release. Keep all four disjoint sets, including zero weights."""
    return _membership(source, source.rows_for(left_ids, coverage="subset"),
                       source.rows_for(right_ids, coverage="subset"))


def _membership(source, left_rows, right_rows):
    ids, w = source.particle_id, source.weight

    def index(rows):
        result = np.full(len(ids), -1, dtype=np.intp)
        result[rows] = np.arange(len(rows))
        return result

    a, b = index(left_rows), index(right_rows)
    left, right = a >= 0, b >= 0
    common = left & right
    return Membership(tally(w), tally(w[left]), tally(w[right]),
                      immutable(ids[left & ~right]), immutable(ids[right & ~left]),
                      immutable(ids[~left & ~right]), immutable(ids[common]), immutable(w[common]),
                      immutable(a[common]), immutable(b[common]))


class RayPassage(NamedTuple):
    """Local coordinates on a single forward pass. All arrays follow common_ids."""
    members: Membership
    entrance: np.ndarray
    exit: np.ndarray
    kinetic_in_j: np.ndarray
    duration_s: np.ndarray

    def residuals(self, *, x_map, y_map):
        """Observed minus predicted x, x', y, y'. The caller specifies both uncoupled maps."""
        predicted = np.column_stack((x_map.apply(self.entrance[:, :2]), y_map.apply(self.entrance[:, 2:])))
        return self.exit - predicted


def section_coordinates(events, frame, *, min_axial_speed_m_s, rows=slice(None)):
    """Local x, dx/ds, y, dy/ds, experiment time, kinetic energy in event row order."""
    plane, direction, visit = events.event_scope()
    center = frame.local_position(plane.center_m)
    if (visit is None or abs(center[2]) > frame.local_roundoff_m(plane.center_m)[2]
            or not np.allclose(frame.rotation[:, 2], plane.normal, rtol=0., atol=1e-12)):
        raise ValueError("Select one visit and a section frame in and following the observed plane")
    velocity = events.velocity_m_s[rows]
    rays = ray_coordinates(frame.local_position(events.position_m[rows]), frame.local_vector(velocity),
                           direction=direction, min_axial_speed_m_s=min_axial_speed_m_s)
    energy = kinetic_energy_j(events.source.species, velocity)
    return immutable(np.column_stack((rays, events.time_s[rows], energy)))


def ray_passage(observation, *, entrance, exit, min_axial_speed_m_s):
    """Each endpoint is a (plane key, frame) pair. Use full passive observations."""
    obs = observation
    if not obs.covers(obs.planes) or not obs.planes:
        raise ValueError("Require complete observations in both directions")
    a, b = (obs.select(plane=key, direction=1, crossing=1) for key, _ in (entrance, exit))
    m = _membership(obs.source, a.parent_rows, b.parent_rows)
    dt = m.difference(a.time_s, b.time_s)
    other = ((obs.direction < 0) | (obs.crossing > 1)) & np.isin(obs.plane_index, [a.selected_plane, b.selected_plane])
    if (a.selected_plane == b.selected_plane or np.any(dt <= 0)
            or np.any(np.isin(obs.particle_id[other], m.common_ids))):
        raise ValueError("Separate reversed or repeated passes before comparing rays")

    start = section_coordinates(a, entrance[1], rows=m.left_rows, min_axial_speed_m_s=min_axial_speed_m_s)
    stop = section_coordinates(b, exit[1], rows=m.right_rows, min_axial_speed_m_s=min_axial_speed_m_s)
    return RayPassage(m, immutable(start[:, :4]), immutable(stop[:, :4]), immutable(start[:, 5]), immutable(dt))


class SpreadComparison(NamedTuple):
    members: Membership
    left_sigma: float | None
    left_common_sigma: float | None
    right_common_sigma: float | None
    right_sigma: float | None


def compare_spread(source, *, left_ids, left, right_ids, right):
    """Whole-arm and paired standard deviations of the same scalar on verified birth subsets."""
    source.require_population()
    rows = source.rows_for(left_ids, coverage="subset"), source.rows_for(right_ids, coverage="subset")
    members = _membership(source, *rows)
    x, y = map(array64, (left, right))
    if x.shape != rows[0].shape or y.shape != rows[1].shape:
        raise ValueError("One scalar per selected ID")

    def sigma(values, weights):
        return float(moments(values, weights=weights).sigma[0]) if weights.any() else None

    a, b = sigma(x, source.weight[rows[0]]), sigma(y, source.weight[rows[1]])
    ab = sigma(x[members.left_rows], members.weights)
    ba = sigma(y[members.right_rows], members.weights)
    return SpreadComparison(members, a, ab, ba, b)


class ArrivalPairs(NamedTuple):
    members: Membership
    delta_time_s: np.ndarray

    def require_all(self):
        if not self.members.population.count or len(self.members.common_ids) != self.members.population.count:
            raise ValueError("Expected one event per parent in both groups")
        return self


def paired_arrivals(left, right) -> ArrivalPairs:
    """Compare the same measured crossing on the same births. Delta is right minus left."""
    left.require_recorded_window()
    right.require_recorded_window()
    if left.event_scope() != right.event_scope():
        raise ValueError("Pairing requires identical plane, direction and crossing")
    rows = left.source.matching_rows(right.source)
    for obs in (left, right):
        if obs.selected_crossing is None and np.any(obs.crossing > 1):
            raise ValueError("Repeated crossings require a common crossing number")
    members = _membership(left.source, left.parent_rows, rows[right.parent_rows])
    return ArrivalPairs(members, immutable(members.difference(left.time_s, right.time_s)))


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


def ordered_crossings(obs, selections, *, by_s=None):
    """Nested visits in original rows, with previous and current times in birth order.

    Only complete histories contribute. Callers reporting exact totals must require
    a recorded window first. Missing records cannot establish a traversal.
    """
    deadline = None if by_s is None else real64(by_s)
    complete = None if obs.complete else np.array([end.complete for end in obs.ends], dtype=bool)
    last = obs.source.time_s
    seen = set()
    for selection in selections:
        (index, direction, crossing), events = obs.crossing_rows(**selection)
        key = obs.planes[index], direction, crossing
        if crossing is None or key in seen:
            raise ValueError("Specify unique crossing events for passage statistics")
        seen.add(key)
        if deadline is not None:
            events = events[obs.time_s[events] <= deadline]
        if complete is not None:
            events = events[complete[obs.parent_rows[events]]]
        rows, times = obs.parent_rows[events], obs.time_s[events]
        if not np.all(times >= last[rows]):
            raise ValueError("Missing upstream event or reversed chronology")
        if len(seen) > 1 and np.any(times == last[rows]):
            raise ValueError("Simultaneous crossings cannot establish ordered passage")
        current = np.full_like(last, np.nan)
        current[rows] = times
        yield key, events, last, current
        last = current
    if not seen:
        raise ValueError("Specify at least one crossing")


class Difference(NamedTuple):
    endpoint: tuple
    members: Membership
    time_ids: np.ndarray
    position_ids: np.ndarray
    velocity_ids: np.ndarray


def first_difference(left, right, selections, *, time_atol_s, position_atol_m, velocity_atol_m_s):
    """First observed discrepancy on an ordered path. Never extrapolate between surfaces."""
    limits = vector((time_atol_s, position_atol_m, velocity_atol_m_s), 3)
    if min(limits) < 0:
        raise ValueError("Comparison tolerance must be nonnegative")
    selections = tuple(selections)
    left.require_recorded_window()
    right.require_recorded_window()
    rows = left.source.matching_rows(right.source)
    a, b = (ordered_crossings(obs, selections) for obs in (left, right))
    for (key, x, _, _), (other, y, _, _) in zip(a, b, strict=True):
        if key != other:
            raise ValueError("Pairing requires identical plane, direction and crossing")
        m = _membership(left.source, left.parent_rows[x], rows[right.parent_rows[y]])
        errors = (abs(m.difference(left.time_s[x], right.time_s[y])),
                  np.max(abs(m.difference(left.position_m[x], right.position_m[y])), axis=1),
                  np.max(abs(m.difference(left.velocity_m_s[x], right.velocity_m_s[y])), axis=1))
        changed = tuple(immutable(m.common_ids[error > limit]) for error, limit in zip(errors, limits))
        if m.only_left_ids.size or m.only_right_ids.size or any(g.size for g in changed):
            return Difference((key[0].key, *key[1:]), m, *changed)
    return None
