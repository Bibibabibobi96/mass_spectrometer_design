"""Select plane, direction and crossing number within one observation."""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from ..geometry.shapes import ObservationPlane, boundary_distance_m, normal_component
from ..particles.release import ParticleRelease
from ..physics.quantities import column64, immutable, integer, integers64, vector
from .motion import MotionOrigin
from .terminal import BoundaryKind, Loss, StopReason, TrackEnd, boundary_key, checked_ends


def recording_planes(planes):
    """Resolve an iterable once and reject ambiguous planes before a calculation starts."""
    planes = tuple(planes)
    if any(type(p) is not ObservationPlane for p in planes) or len({p.key for p in planes}) != len(planes):
        raise ValueError("Observation plane must be unique by instance and name")
    return planes


@dataclass(frozen=True, slots=True)
class Recording:
    """Ends for every birth, events on named planes, plus optional full IDs and clock windows."""
    planes: tuple[ObservationPlane, ...] = ()
    particle_ids: tuple[int, ...] = ()
    windows_s: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "planes", recording_planes(self.planes))
        ids = tuple(sorted(map(int, integers64(self.particle_ids))))
        windows = tuple(sorted(vector(w, 2) for w in self.windows_s))
        if len(set(ids)) != len(ids) or any(lo > hi for lo, hi in windows):
            raise ValueError("Specify unique diagnostic IDs and increasing clock windows")
        object.__setattr__(self, "particle_ids", ids)
        object.__setattr__(self, "windows_s", windows)

    def covers(self, other):
        """A diagnostic interval never stands in for a whole particle or a whole plane."""
        return (set(self.planes) >= set(other.planes) and set(self.particle_ids) >= set(other.particle_ids)
                and all(any(lo <= a <= b <= hi for lo, hi in self.windows_s) for a, b in other.windows_s))


def resolve_plane_index(planes, plane):
    """Use the same unambiguous plane for a stopping condition and event selection."""
    matching = [index for index, item in enumerate(planes)
                if plane == item or plane == item.key or plane == item.name]
    if len(matching) != 1:
        raise ValueError("Ambiguous plane, specify instance and name")
    return matching[0]


@dataclass(frozen=True)
class Observation:
    """Directed, aperture-qualified crossings and one independent end record per birth."""

    planes: tuple[ObservationPlane, ...]
    directions: tuple[int, ...]
    particle_id: np.ndarray
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    plane_index: np.ndarray
    direction: np.ndarray
    crossing: np.ndarray
    ends: tuple[TrackEnd, ...]
    selected_plane: int | None = None
    selected_direction: int | None = None
    selected_crossing: int | None = None
    method: str = field(kw_only=True)
    source: ParticleRelease = field(kw_only=True, repr=False, compare=False)
    origin: MotionOrigin | None = field(default=None, kw_only=True, repr=False, compare=False)
    parent_rows: np.ndarray = field(init=False, repr=False, compare=False)

    @classmethod
    def from_crossings(cls, source, planes, rows, ends, *, method, origin=None):
        """Complete two-direction recording, including a possible end-only request."""
        columns = tuple(zip(*rows, strict=True)) if rows else ((),)*7
        return cls(planes, (-1, 1) if planes else (), *columns, tuple(ends),
                   method=method, source=source, origin=origin)

    @classmethod
    def from_ends(cls, source, ends, *, method, origin=None):
        """End-only extraction makes no claim about observation planes or crossings."""
        return cls(planes=(), directions=(), particle_id=(), time_s=(), position_m=(), velocity_m_s=(),
                   plane_index=(), direction=(), crossing=(), ends=ends, method=method, source=source, origin=origin)

    def __post_init__(self):
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("Specify actual event extraction method")
        planes = recording_planes(self.planes)
        directions = tuple(map(integer, self.directions))
        if bool(planes) != bool(directions):
            raise ValueError("Specify planes and recorded directions together")
        if len(set(directions)) != len(directions) or not set(directions) <= {-1, 1}:
            raise ValueError("Direction must be -1 or +1")
        object.__setattr__(self, "planes", planes)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "particle_id", integers64(self.particle_id))
        count = len(self.particle_id)
        for column in ("plane_index", "direction", "crossing"):
            array = integers64(getattr(self, column))
            if len(array) != count:
                raise ValueError("Event column lengths differ")
            object.__setattr__(self, column, array)
        for column, shape in (("time_s", (count,)), ("position_m", (count, 3)),
                              ("velocity_m_s", (count, 3))):
            object.__setattr__(self, column, column64(getattr(self, column), shape))
        if (np.any(self.plane_index < 0) or np.any(self.plane_index >= len(planes))
                or not set(self.direction) <= set(directions) or np.any(self.crossing < 1)):
            raise ValueError("Invalid event plane index, direction or crossing")
        if not isinstance(self.source, ParticleRelease):
            raise ValueError("Bind observation to birth population")
        if self.origin is not None:
            self.source.require_same_births(self.origin.source)
        object.__setattr__(self, "ends", checked_ends(self.source, self.ends))
        rows = self.source.rows_for(self.particle_id, coverage="events")
        if np.any(self.time_s < self.source.time_s[rows]):
            raise ValueError("Event before particle birth")
        object.__setattr__(self, "parent_rows", immutable(rows))
        self._validate_selection()
        self._validate_events()

    def _validate_selection(self):
        for name in ("selected_plane", "selected_direction", "selected_crossing"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, integer(getattr(self, name)))
        if self.selected_plane is not None and not 0 <= self.selected_plane < len(self.planes):
            raise ValueError("Unobserved plane")
        if self.selected_direction is not None and self.selected_direction not in self.directions:
            raise ValueError("Unobserved direction")
        if self.selected_crossing is not None and self.selected_crossing < 1:
            raise ValueError("Crossing numbers start at one")

    def _validate_events(self):
        for plane_i in np.unique(self.plane_index):
            plane = self.planes[plane_i]
            mask = self.plane_index == plane_i
            p = self.position_m[mask]
            if (np.any(boundary_distance_m(plane, p))
                    or not np.all(plane.in_aperture(p))
                    or np.any(normal_component(self.velocity_m_s[mask], plane.normal)*self.direction[mask] <= 0)):
                raise ValueError("Crossing outside aperture or inconsistent normal velocity")
        previous = {}
        for row, plane, direction, n, t in zip(self.parent_rows, self.plane_index, self.direction,
                                              self.crossing, self.time_s, strict=True):
            end = self.ends[row]
            if end.stop_s is not None and t > end.stop_s:
                raise ValueError("Event after stop")
            if ((self.selected_plane is not None and self.selected_plane != plane)
                    or (self.selected_direction is not None and self.selected_direction != direction)):
                raise ValueError("Event differs from observation selection")
            key = row, plane, direction
            prior, time = previous.get(key, (0, -np.inf))
            if (t <= time or (self.selected_crossing is None and n != prior+1)
                    or (self.selected_crossing is not None and (n != self.selected_crossing or prior))):
                raise ValueError("Number valid crossings consecutively in increasing time per particle, plane and direction")
            previous[key] = n, t

    @cached_property
    def complete(self):
        return all(end.complete for end in self.ends)

    @property
    def unfiltered_two_way(self):
        """Recorded scope only. Individual histories may still be incomplete."""
        return (len(self.directions) == 2
                and self.selected_plane is self.selected_direction is self.selected_crossing is None)

    def covers(self, planes):
        """A passive extraction must retain both directions and all crossings."""
        return self.planes == tuple(planes) and (not self.planes or self.unfiltered_two_way and self.complete)

    @classmethod
    def assemble(cls, planes, parts):
        """Project disjoint plane members from a single verified motion, in request order."""
        planes = recording_planes(planes)
        first, *rest = parts
        if not rest and first.covers(planes):
            return first
        owners = {}
        for obs in (first, *rest):
            if first.origin is None or obs.method != first.method or first.ends != obs.ends or not obs.covers(obs.planes):
                raise ValueError("Require complete observations with the same method and ends")
            first.origin.require_same(obs.origin)
            for i, plane in enumerate(obs.planes):
                if plane in planes:
                    if plane in owners:
                        raise ValueError("Ambiguous observation owner")
                    owners[plane] = obs, i
        if set(owners) != set(planes):
            raise ValueError("Missing observation planes")
        if not planes:
            return cls.from_ends(first.source, first.ends, method=first.method, origin=first.origin)
        columns = ("particle_id", "time_s", "position_m", "velocity_m_s", "plane_index", "direction", "crossing")
        chunks = [[] for _ in columns]
        for j, plane in enumerate(planes):
            obs, i = owners[plane]
            rows = np.flatnonzero(obs.plane_index == i)
            for chunk, name in zip(chunks, columns):
                chunk.append(np.full(len(rows), j) if name == "plane_index" else getattr(obs, name)[rows])
        values = [np.concatenate(chunk) for chunk in chunks]
        order = np.argsort(first.source.rows_for(values[0], coverage="events"), kind="stable")
        return cls(planes, (-1, 1), *(v[order] for v in values), first.ends, method=first.method,
                   source=first.source, origin=first.origin)

    def end_for(self, particle_id):
        """Find a terminal record even if this particle has no selected event."""
        row, = self.source.rows_for([particle_id], coverage="subset")
        return self.ends[row]

    def with_absorbing_electrodes(self, targets):
        """Apply an explicit model to resolved, terminal electrode contacts only."""
        keys = frozenset(map(boundary_key, targets))

        def apply(end):
            hit = end.boundary
            if (end.reason is StopReason.CONTACT and hit is not None and not hit.reflected
                    and hit.kind is BoundaryKind.ELECTRODE and hit.target in keys):
                return replace(end, loss=Loss.ABSORBED)
            return end

        return replace(self, ends=tuple(map(apply, self.ends)))

    def require_recorded_window(self):
        """Reject known gaps. This does not certify event detection or numerical accuracy."""
        if not self.planes or not self.complete:
            raise ValueError("Insufficient observation coverage, incomplete or missing records")

    def crossing_rows(self, *, plane, direction, crossing=None):
        """Resolve the scope and original record indices without rebuilding observations."""
        index = resolve_plane_index(self.planes, plane)
        direction = integer(direction)
        crossing = None if crossing is None else integer(crossing)
        if direction not in self.directions or crossing is not None and crossing < 1:
            raise ValueError("Specify a recorded direction and a positive crossing number")
        if (self.selected_plane is not None and index != self.selected_plane
                or self.selected_direction is not None and direction != self.selected_direction
                or self.selected_crossing is not None and crossing != self.selected_crossing):
            raise ValueError("Reselect from original data to change observation conditions")
        mask = (self.plane_index == index) & (self.direction == direction)
        if crossing is not None:
            mask &= self.crossing == crossing
        return (index, direction, crossing), np.flatnonzero(mask)

    def select(self, *, plane, direction, crossing=None):
        (index, direction, crossing), rows = self.crossing_rows(plane=plane, direction=direction, crossing=crossing)
        columns = ("particle_id", "time_s", "position_m", "velocity_m_s",
                   "plane_index", "direction", "crossing")
        return replace(self, selected_plane=index, selected_direction=direction, selected_crossing=crossing,
                       **{column: getattr(self, column)[rows] for column in columns})

    def event_scope(self):
        """Return the definition shared by every row, including an empty selection."""
        plane = self.selected_plane
        direction = self.selected_direction
        if plane is None and len(self.planes) == 1:
            plane = 0
        if direction is None and len(self.directions) == 1:
            direction = self.directions[0]
        if plane is None or direction is None:
            raise ValueError("Select unique active plane and direction")
        return self.planes[plane], direction, self.selected_crossing

    def event_rows_in_birth_order(self):
        """Invert the event mapping only for a one-to-one measurement."""
        n = len(self.source.particle_id)
        rows = np.full(n, -1, dtype=np.intp)
        rows[self.parent_rows] = np.arange(len(self.parent_rows))
        if len(self.parent_rows) != n or np.any(rows < 0):
            raise ValueError("Comparison requires exactly one event per parent")
        return rows

    def reference_release(self):
        """Selected crossings as independent probes. No continued history or control state."""
        self.require_recorded_window()
        if self.event_scope()[2] is None or not len(self.particle_id):
            raise ValueError("Select one recorded visit, including direction and ordinal")
        return replace(self.source.batch(self.particle_id), time_s=self.time_s,
                       position_m=self.position_m, velocity_m_s=self.velocity_m_s,
                       state_kind="crossing", role="reference")

    def tof_s(self):
        return self.time_s - self.source.time_s[self.parent_rows]
