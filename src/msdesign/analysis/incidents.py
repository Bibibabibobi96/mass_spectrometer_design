"""Selections are derived from one motion record. Never accept a detached hit list."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..particles.release import ids
from ..physics.quantities import boolean, immutable, real_fields, vector
from ..tracing.observations import Observation, resolve_plane_index
from ..tracing.terminal import Loss, State, boundary_key
from .acceptance import Outcomes
from .beam import _limits, _passage_outcomes, contact_outcomes
from .population import event_totals


def on_face(end, plane, offset_m, tolerance_m):
    return (end.last is not None and end.last.time_s == end.stop_s
            and plane.in_aperture(end.last.position_m)
            and abs(plane.signed_distance_m(end.last.position_m)+offset_m) <= tolerance_m)


@dataclass(frozen=True, eq=False, kw_only=True)
class Incidents:
    """A passive crossing, a terminal contact or a terminal contact after an inward crossing.

    rows address the original observation (crossings or ends). A terminal state by
    itself does not establish incident velocity. gate_s is a closed physical window.
    """
    observation: Observation
    plane: object = None
    crossing: int | None = None
    direction: int = -1
    target: tuple[str, str] | None = None
    gate_s: tuple[float, float] | None = None
    end_on: tuple[str, ...] = ()
    offset_m: float = 0.
    depth_atol_m: float = 0.
    absorbed: bool = False
    outcomes: Outcomes = field(init=False)
    rows: np.ndarray = field(init=False)
    entrance_rows: np.ndarray | None = field(init=False, default=None)

    def __post_init__(self):
        obs = self.observation
        obs.source.require_population()
        start, stop = -np.inf, np.inf
        if self.gate_s is not None:
            start, stop = vector(self.gate_s, 2)
            if start > stop:
                raise ValueError("Reversed incident window")
            object.__setattr__(self, "gate_s", (start, stop))
        if boolean(self.absorbed) and self.target is None:
            raise ValueError("Absorption requires a physical target")
        real_fields(self, "offset_m", "depth_atol_m")
        if min(self.offset_m, self.depth_atol_m) < 0:
            raise ValueError("Require nonnegative depth and tolerance")
        if self.plane is None and (self.crossing is not None or self.direction != -1):
            raise ValueError("Direction and visit number require a plane")
        if (self.plane is None or self.target is None) and (self.offset_m or self.depth_atol_m):
            raise ValueError("Active depth requires a plane and a body")
        if self.plane is not None:
            if not obs.unfiltered_two_way:
                raise ValueError("Use original two-way observations")
            face = obs.planes[resolve_plane_index(obs.planes, self.plane)]
            if face.radius_m is None and face.half_widths_m is None:
                raise ValueError("Specify a finite sensitive area")
            object.__setattr__(self, "plane", face)
        if self.target is None:
            if self.plane is None:
                raise ValueError("Specify a sensitive area or a body")
            _, rows = obs.crossing_rows(plane=face, direction=self.direction, crossing=self.crossing)
            rows = rows[(start <= obs.time_s[rows]) & (obs.time_s[rows] <= stop)]
            seen = np.zeros(len(obs.ends), dtype=bool)
            seen[obs.parent_rows[rows]] = True
            deadline, stops = _limits(None if self.gate_s is None else stop, self.end_on)
            object.__setattr__(self, "end_on", tuple(sorted(stops)))
            result = _passage_outcomes(obs, seen, deadline, stops)
            rows = rows[np.isin(obs.particle_id[rows], result.passed_ids)]
        else:
            if self.end_on:
                raise ValueError("Only a passive passage has configurable stopping conditions")
            object.__setattr__(self, "target", boundary_key(self.target))
            rows, result = self._terminal(start, stop)
        object.__setattr__(self, "outcomes", result)
        object.__setattr__(self, "rows", immutable(rows))

    def _terminal(self, start, stop):
        obs, face = self.observation, self.plane
        eligible = contact_outcomes(obs, target=self.target)
        if self.plane is not None:
            (index, _, _), rows = obs.crossing_rows(plane=face, direction=self.direction, crossing=self.crossing)
            if self.direction != -1:
                raise ValueError("Orient the entrance normal outwards")
            last = np.full(len(obs.ends), -np.inf)
            at_plane = obs.plane_index == index
            np.maximum.at(last, obs.parent_rows[at_plane], obs.time_s[at_plane])
            matched = np.full(len(obs.ends), -1, dtype=np.int64)
            chosen = rows[obs.time_s[rows] == last[obs.parent_rows[rows]]]
            matched[obs.parent_rows[chosen]] = chosen
            tied = at_plane & (obs.time_s == last[obs.parent_rows])
            ambiguous = np.bincount(obs.parent_rows[tied], minlength=len(last)) > 1
        accepted, pending = [], []
        failed, missing = eligible.failed_ids.tolist(), eligible.missing_ids.tolist()
        for i in obs.source.rows_for(eligible.passed_ids, coverage="subset"):
            end = obs.ends[i]
            if not start <= end.stop_s <= stop:
                failed.append(end.particle_id)
            elif face is not None and ambiguous[i]:
                missing.append(end.particle_id)
            elif face is not None and matched[i] < 0:
                failed.append(end.particle_id)
            elif self.plane is not None and (end.last is None or end.last.time_s != end.stop_s):
                missing.append(end.particle_id)
            elif self.plane is not None and not on_face(end, face, self.offset_m, self.depth_atol_m):
                failed.append(end.particle_id)
            elif self.absorbed and end.loss is not Loss.ABSORBED:
                missing.append(end.particle_id)
            else:
                accepted.append(i)
        for i in obs.source.rows_for(eligible.pending_ids, coverage="subset"):
            end = obs.ends[i]
            (failed if end.stop_s is not None and end.stop_s > stop else pending).append(end.particle_id)
        rows = ids(accepted)
        result = Outcomes(source=obs.source, origin=obs.origin, passed_ids=obs.source.particle_id[rows],
                          failed_ids=failed, missing_ids=missing, pending_ids=pending)
        if self.plane is not None:
            object.__setattr__(self, "entrance_rows", immutable(matched[rows]))
        return rows, result

    @property
    def parent_rows(self):
        return self.rows if self.target is not None else self.observation.parent_rows[self.rows]

    @property
    def source(self):
        return self.observation.source

    @property
    def particle_id(self):
        return self.source.particle_id[self.parent_rows]

    @cached_property
    def time_s(self):
        if self.target is None:
            return immutable(self.observation.time_s[self.rows])
        return immutable(np.array([self.observation.ends[i].stop_s for i in self.rows]))

    @property
    def totals(self):
        return event_totals(self.source, parent_rows=self.parent_rows)

    def entrance(self, index):
        """The measured crossing, never the frozen, reflected or missing final velocity."""
        if self.plane is None:
            raise ValueError("No recorded incident state")
        row = (self.rows if self.target is None else self.entrance_rows)[index]
        obs = self.observation
        return State(obs.time_s[row], obs.position_m[row], obs.velocity_m_s[row])


@dataclass(frozen=True, eq=False, kw_only=True)
class Interactions:
    """Retain original contact rows including reflections and the actual incident state."""
    trace: object
    target: tuple[str, str]
    surface: tuple[str, str] | None = None
    action: str | None = None
    rows: np.ndarray = field(init=False)

    def __post_init__(self):
        self.source.require_population()
        object.__setattr__(self, "target", boundary_key(self.target))
        if self.surface is not None:
            object.__setattr__(self, "surface", boundary_key(self.surface))
        if self.action not in (None, "stop", "reflect", "absorb"):
            raise ValueError("Specify a recorded interaction")
        rows = ids(i for i, hit in enumerate(self.trace.contacts)
                   if hit.event.target == self.target and (self.surface is None or hit.surface == self.surface)
                   and (self.action is None or hit.action == self.action))
        object.__setattr__(self, "rows", rows)

    @property
    def source(self):
        return self.trace.observation.source

    @cached_property
    def particle_id(self):
        return ids(self.trace.contacts[i].particle_id for i in self.rows)

    @cached_property
    def parent_rows(self):
        return immutable(self.source.rows_for(self.particle_id, coverage="events"))

    @cached_property
    def time_s(self):
        return immutable(np.array([self.trace.contacts[i].event.time_s for i in self.rows]))

    @property
    def totals(self):
        return event_totals(self.source, parent_rows=self.parent_rows)

    def entrance(self, index):
        return self.trace.contacts[self.rows[index]].incident
