"""Compute transmission and final states with original population weights."""

from collections import defaultdict
from collections.abc import Mapping
from itertools import groupby
from typing import NamedTuple

import numpy as np

from ..particles.release import ids
from ..physics.quantities import immutable, integer, real64
from ..tracing.observations import resolve_plane_index
from ..tracing.snapshots import SampleStatus
from ..tracing.terminal import Attribution, BoundaryKind, Loss, ParticleStatus, StopReason, boundary_key
from .acceptance import Outcomes, acceptance_map
from .population import EventTotals, Tally, event_totals, tally


class TerminalCount(NamedTuple):
    status: ParticleStatus
    reason: StopReason
    loss: Loss | None
    kind: BoundaryKind | None
    target: tuple[str, str] | None
    basis: Attribution | None
    reflected: bool
    count: int
    weight: float


def terminal_counts(obs):
    """One contribution per birth. A reflected or departed particle can still be active."""
    groups = defaultdict(list)
    for end, weight in zip(obs.ends, obs.source.weight, strict=True):
        groups[end.outcome].append(weight)
    return tuple(TerminalCount(*key, *tally(np.asarray(values))) for key, values in groups.items())


def arrival_totals(source, obs) -> EventTotals:
    """One selected plane and direction, with the original denominator and all repeats."""
    obs.require_recorded_window()
    obs.source.require_same_births(source)
    obs.event_scope()
    return event_totals(source, parent_rows=obs.parent_rows)


def transmission(source, obs) -> float:
    """Weighted arrival fraction over the complete recorded observation window."""
    fraction = arrival_totals(source, obs).parent_fraction
    if fraction is None:
        raise ValueError("Transmission undefined for empty or zero-weight population")
    return fraction


def passage(obs, *, plane, direction, crossing):
    """Assess one independent branch. None denotes an unrecorded scope, never zero hits."""
    direction, crossing = integer(direction), integer(crossing)
    if direction not in (-1, 1) or crossing < 1:
        raise ValueError("Specify direction and positive crossing number")
    if any(v is not None for v in (obs.selected_plane, obs.selected_direction, obs.selected_crossing)):
        raise ValueError("Branch statistics require original observations")
    if direction not in obs.directions or not any(p.key == plane or p == plane or p.name == plane for p in obs.planes):
        return None
    return arrival_outcomes(obs.select(plane=plane, direction=direction, crossing=crossing))


def _limits(by_s, end_on):
    stops = frozenset(end_on)
    if not stops <= {StopReason.CONTACT, StopReason.DOMAIN_EXIT}:
        raise ValueError("Only a recorded terminal contact or domain exit can close this passage task")
    return None if by_s is None else real64(by_s), stops


def arrival_outcomes(obs, *, by_s=None, end_on=()) -> Outcomes:
    """Selected passage through an optional inclusive deadline or declared terminal boundary."""
    obs.event_scope()
    deadline, stops = _limits(by_s, end_on)
    seen = np.zeros(len(obs.ends), dtype=bool)
    seen[obs.parent_rows if deadline is None else obs.parent_rows[obs.time_s <= deadline]] = True
    passed, failed, pending, missing = [], [], [], []
    for hit, end in zip(seen, obs.ends, strict=True):
        if not end.complete:
            group = missing
        elif hit:
            group = passed
        elif (end.loss is not None or end.reason in stops
              or deadline is not None and end.stop_s is not None and end.stop_s >= deadline):
            group = failed
        elif end.reason in (StopReason.DURATION, StopReason.PLANE):
            group = pending
        else:
            group = missing
        group.append(end.particle_id)
    return Outcomes(source=obs.source, origin=obs.origin, passed_ids=passed, failed_ids=failed,
                    pending_ids=pending, missing_ids=missing)


def contact_outcomes(obs, *, target):
    """Was the terminating contact on this body? No inference of absorption or a detector signal."""
    target = boundary_key(target)
    passed, failed, pending, missing = [], [], [], []
    for end in obs.ends:
        event = end.boundary
        if not end.complete:
            group = missing
        elif end.reason is StopReason.CONTACT and event is not None and event.target is not None:
            group = passed if event.target == target else failed
        elif end.reason in (StopReason.DURATION, StopReason.PLANE):
            group = pending
        elif end.loss is Loss.APERTURE:
            group = failed
        else:
            group = missing
        group.append(end.particle_id)
    return Outcomes(source=obs.source, origin=obs.origin, passed_ids=passed, failed_ids=failed,
                    pending_ids=pending, missing_ids=missing)


def final_transmission(source, obs) -> float:
    """Weighted eventual passage only when every positive-weight outcome is known."""
    obs.require_recorded_window()
    obs.source.require_same_births(source)
    result = arrival_outcomes(obs)
    totals = result.totals()
    if not totals.population.weight:
        raise ValueError("Transmission undefined for empty or zero-weight population")
    for group in (result.pending_ids, result.missing_ids):
        rows = source.rows_for(group, coverage="events")
        unresolved = rows[source.weight[rows] > 0]
        if len(unresolved):
            end = obs.ends[unresolved[0]]
            raise ValueError(f"Final transmission unknown for particle ID {end.particle_id} "
                             f"Target event absent, termination {end.reason.value}")
    return totals.passed.weight_ratio_to(totals.population)


class Stage(NamedTuple):
    plane: tuple[str, str]
    direction: int
    crossing: int
    population: Tally
    entered: Tally
    arrived: Tally
    not_arrived_ids: tuple[int, ...]

    @property
    def cumulative_fraction(self):
        return self.arrived.weight_ratio_to(self.population)

    @property
    def conditional_fraction(self):
        return self.arrived.weight_ratio_to(self.entered)


def directed_crossings(path):
    """Number a complete ordered list of (plane key, direction) from the start of observation."""
    counts = {}
    for key, direction in path:
        count = counts.get((key, direction), 0) + 1
        counts[key, direction] = count
        yield dict(plane=key, direction=direction, crossing=count)


class Passage(NamedTuple):
    outcomes: Outcomes
    matched_rows: tuple[tuple[int, ...], ...]
    conflict_rows: tuple[int | None, ...]


def assess_path(observation, *, path, strict=False, accepted=None, by_s=None, end_on=()):
    """Ordered subsequence or exact sequence on the named planes only. Never renumber visits.

    The optional aperture mask qualifies original observation rows. A deadline is inclusive.
    A tied group cannot establish a strict temporal order between two of its members.
    """
    obs = observation
    expected = tuple((resolve_plane_index(obs.planes, key), integer(d)) for key, d in path)
    if not expected or any(d not in (-1, 1) for _, d in expected) or type(strict) is not bool:
        raise ValueError("Specify a directed path and an explicit ordering rule")
    if (set(obs.directions) != {-1, 1} or any(v is not None for v in (
            obs.selected_plane, obs.selected_direction, obs.selected_crossing))):
        raise ValueError("Use original two-way observations before filtering")
    mask = np.ones(len(obs.time_s), bool) if accepted is None else np.asarray(accepted)
    if mask.dtype != bool or mask.shape != obs.time_s.shape:
        raise ValueError("Qualify original event rows")
    deadline, stops = _limits(by_s, end_on)
    scope = {plane for plane, _ in expected}
    visits = defaultdict(list)
    for i in np.argsort(obs.time_s, kind="stable"):
        if deadline is not None and obs.time_s[i] > deadline:
            break
        if obs.plane_index[i] in scope:
            visits[obs.parent_rows[i]].append(i)

    passed, failed, pending, missing = [], [], [], []
    matched, conflicts = [], []
    for row, end in enumerate(obs.ends):
        history = visits[row]
        hits, conflict, ambiguous = [], None, False
        for _, group in groupby(history, key=obs.time_s.__getitem__):
            batch = tuple(group)
            valid = {(obs.plane_index[i], obs.direction[i]): int(i) for i in batch if mask[i]}
            j = len(hits)
            if strict and len(batch) > 1:
                ambiguous = True
                break
            if j < len(expected) and expected[j] in valid:
                hits.append(valid[expected[j]])
                if j+1 < len(expected) and expected[j+1] != expected[j] and expected[j+1] in valid:
                    ambiguous = True
            elif strict:
                conflict = int(batch[0])
                break
        matched.append(tuple(hits))
        conflicts.append(conflict)
        reached = end.reason in stops or (deadline is not None and end.stop_s is not None and end.stop_s >= deadline)
        if not end.complete or ambiguous and (strict or len(hits) < len(expected)):
            group = missing
        elif conflict is not None:
            group = failed
        elif len(hits) == len(expected) and (not strict or deadline is None or reached or end.loss):
            group = passed
        elif reached or end.loss is not None:
            group = failed
        elif end.reason in (StopReason.DURATION, StopReason.PLANE):
            group = pending
        else:
            group = missing
        group.append(end.particle_id)
    result = Outcomes(source=obs.source, origin=obs.origin, passed_ids=passed, failed_ids=failed,
                      pending_ids=pending, missing_ids=missing)
    return Passage(result, tuple(matched), tuple(conflicts))


def hold_outcomes(snapshots, *, inside, covered=None, exited_ids=()):
    """Require presence over the closed interval. A sampled mask alone cannot prove continuity."""
    mask, status = np.asarray(inside), snapshots.status
    if mask.dtype != bool or mask.shape != status.shape or len(mask) < 2:
        raise ValueError("One region mask per recorded instant, including both endpoints")
    proof = np.zeros_like(mask[1:]) if covered is None else np.asarray(covered)
    if proof.dtype != bool or proof.shape != mask[1:].shape:
        raise ValueError("Provide independent evidence of continuous residence per interval")
    present = status == SampleStatus.PRESENT
    failed = np.any(~(mask & present) & ~snapshots.unresolved, axis=0)
    exited = snapshots.source.rows_for(exited_ids, coverage="subset")
    failed |= np.isin(snapshots.parent_rows, exited)
    passed = ~failed & (mask & present).all(axis=0) & proof.all(axis=0)
    future = status == SampleStatus.NOT_COMPUTED
    pending = (~failed & future.any(axis=0) & ~(snapshots.unresolved & ~future).any(axis=0)
               & (proof | future[1:]).all(axis=0))
    ids = snapshots.particle_ids
    return Outcomes(source=snapshots.source, origin=snapshots.origin, passed_ids=ids[passed], failed_ids=ids[failed],
                    pending_ids=ids[pending], missing_ids=ids[~(passed | failed | pending)])


def dynamic_aperture(observation, *, path, coordinates, particle_ids, edges, sample_weights,
                     axes=None, by_s=None, end_on=()):
    """Finite-horizon survival on a declared path. The path ends at the tested section."""
    source = observation.source
    source.require_population()
    if set(observation.directions) != {-1, 1} or any(v is not None for v in (
            observation.selected_plane, observation.selected_direction, observation.selected_crossing)):
        raise ValueError("Aperture requires complete two-way crossing coverage")
    for _, arrival, last, _ in _path(source, observation, directed_crossings(path)):
        if np.any(arrival.time_s == last[arrival.parent_rows]):
            raise ValueError("Distinct return sections must advance the clock")
    outcomes = arrival_outcomes(arrival, by_s=by_s, end_on=end_on)
    cells = acceptance_map(outcomes, coordinates, particle_ids=particle_ids,
                           edges=edges, sample_weights=sample_weights, axes=axes)
    return outcomes, cells


def _path(source, observation, selections):
    """Stream ordered rows. Reject downstream-only IDs even for same-time surfaces."""
    observation.require_recorded_window()
    observation.source.require_same_births(source)
    last = source.time_s
    seen = set()
    for selection in selections:
        selected = observation.select(**selection)
        plane, direction, crossing = selected.event_scope()
        key = plane.key, direction, crossing
        if crossing is None or key in seen:
            raise ValueError("Specify unique crossing events for passage statistics")
        seen.add(key)
        rows = selected.parent_rows
        if not np.all(selected.time_s >= last[rows]):
            raise ValueError("Missing upstream event or reversed chronology")
        if len(seen) > 1 and np.any(selected.time_s == last[rows]):
            raise ValueError("Simultaneous crossings cannot establish ordered passage")
        current = np.full_like(last, np.nan)
        current[rows] = selected.time_s
        yield key, selected, last, current
        last = current
    if not seen:
        raise ValueError("Specify at least one crossing")


def ordered_arrivals(source, observation, selections) -> tuple[Stage, ...]:
    """First unobserved stage is not a physical cause of loss."""
    source.require_population()
    population = entered = tally(source.weight)
    stages = []
    for key, selected, last, current in _path(source, observation, selections):
        arrived = tally(source.weight[selected.parent_rows])
        missed = source.particle_id[np.isfinite(last) & np.isnan(current)]
        stages.append(Stage(*key, population, entered, arrived, tuple(missed.tolist())))
        entered = arrived
    return tuple(stages)


class SegmentTimes(NamedTuple):
    particle_ids: np.ndarray
    weights: np.ndarray
    endpoints: tuple
    duration_s: np.ndarray


def _origins(source, origin_s):
    if isinstance(origin_s, Mapping):
        rows = source.rows_for(ids(origin_s), coverage="complete")
        origin = np.empty_like(source.time_s)
        origin[rows] = [real64(t) for t in origin_s.values()]
        return origin
    if isinstance(origin_s, str) and origin_s == "birth":
        return source.time_s
    return np.full_like(source.time_s, real64(origin_s))


def event_delays(observation, *, origin_s):
    """One delay per recorded crossing relative to birth, a common trigger or verified origins by ID."""
    observation.require_recorded_window()
    observation.event_scope()
    origins = _origins(observation.source, origin_s)
    delay = observation.time_s - origins[observation.parent_rows]
    if np.any(delay < 0):
        raise ValueError("Event predates the specified origin")
    return immutable(delay)


def segment_times(observation, selections, *, origin_s):
    """Only final arrivals, one row per ID. Origin follows event_delays."""
    source = observation.source
    source.require_population()
    origin = _origins(source, origin_s)
    endpoints, times = [], [origin]
    for key, _, _, current in _path(source, observation, selections):
        endpoints.append(key)
        times.append(current)
    rows = np.flatnonzero(np.isfinite(times[-1]))
    intervals = np.diff(np.column_stack([t[rows] for t in times]), axis=1)
    if np.any(intervals < 0):
        raise ValueError("Segment starts before clock origin")
    return SegmentTimes(immutable(source.particle_id[rows]), immutable(source.weight[rows]),
                        tuple(endpoints), immutable(intervals))

