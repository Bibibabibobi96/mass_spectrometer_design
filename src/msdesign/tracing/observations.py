"""选择同一份观测中的有效面、方向和过面序号。"""

from dataclasses import dataclass, field, replace

import numpy as np

from ..geometry.shapes import ObservationPlane, boundary_distance_m, normal_component
from ..particles.release import ParticleRelease, ids, numeric
from ..physics.quantities import immutable, integer
from .motion import MotionOrigin
from .terminal import BoundaryKind, Loss, StopReason, TrackEnd, boundary_key, checked_ends


def recording_planes(planes):
    """Resolve an iterable once and reject ambiguous planes before a calculation starts."""
    planes = tuple(planes)
    if any(type(p) is not ObservationPlane for p in planes) or len({p.key for p in planes}) != len(planes):
        raise ValueError("观测面须按实例和面名唯一")
    return planes


def resolve_plane_index(planes, plane):
    """Use the same unambiguous plane for a stopping condition and event selection."""
    matching = [index for index, item in enumerate(planes)
                if plane == item or plane == item.key or plane == item.name]
    if len(matching) != 1:
        raise ValueError("无法唯一确定所选面，请指定实例和面名")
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
            raise ValueError("观测须说明实际的事件提取方法")
        planes = recording_planes(self.planes)
        directions = tuple(map(integer, self.directions))
        if bool(planes) != bool(directions):
            raise ValueError("观测面和记录方向须同时给出")
        if len(set(directions)) != len(directions) or not set(directions) <= {-1, 1}:
            raise ValueError("方向须取 -1 或 +1")
        object.__setattr__(self, "planes", planes)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "particle_id", ids(self.particle_id))
        count = len(self.particle_id)
        for column in ("plane_index", "direction", "crossing"):
            array = ids(getattr(self, column))
            if len(array) != count:
                raise ValueError("各事件列必须等长")
            object.__setattr__(self, column, array)
        for column, shape in (("time_s", (count,)), ("position_m", (count, 3)),
                              ("velocity_m_s", (count, 3))):
            object.__setattr__(self, column, numeric(getattr(self, column), shape))
        if (np.any(self.plane_index < 0) or np.any(self.plane_index >= len(planes))
                or not set(self.direction) <= set(directions) or np.any(self.crossing < 1)):
            raise ValueError("事件面索引、方向或过面序号无效")
        if not isinstance(self.source, ParticleRelease):
            raise ValueError("观测必须绑定出生母群")
        if self.origin is not None:
            self.source.require_same_births(self.origin.source)
        object.__setattr__(self, "ends", checked_ends(self.source, self.ends))
        rows = self.source.rows_for(self.particle_id, coverage="events")
        if np.any(self.time_s < self.source.time_s[rows]):
            raise ValueError("事件早于相应粒子的出生时间")
        object.__setattr__(self, "parent_rows", immutable(rows))
        self._validate_selection()
        self._validate_events()

    def _validate_selection(self):
        for name in ("selected_plane", "selected_direction", "selected_crossing"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, integer(getattr(self, name)))
        if self.selected_plane is not None and not 0 <= self.selected_plane < len(self.planes):
            raise ValueError("所选面未观测")
        if self.selected_direction is not None and self.selected_direction not in self.directions:
            raise ValueError("所选方向未观测")
        if self.selected_crossing is not None and self.selected_crossing < 1:
            raise ValueError("过面序号从 1 起")

    def _validate_events(self):
        for plane_i in np.unique(self.plane_index):
            plane = self.planes[plane_i]
            mask = self.plane_index == plane_i
            p = self.position_m[mask]
            if (np.any(boundary_distance_m(plane, p))
                    or not np.all(plane.in_aperture(p))
                    or np.any(normal_component(self.velocity_m_s[mask], plane.normal)*self.direction[mask] <= 0)):
                raise ValueError("穿面须在有效面内且法向速度与方向相符")
        previous = {}
        for row, plane, direction, n, t in zip(self.parent_rows, self.plane_index, self.direction,
                                              self.crossing, self.time_s, strict=True):
            end = self.ends[row]
            if end.stop_s is not None and t > end.stop_s:
                raise ValueError("事件晚于停止时刻")
            if ((self.selected_plane is not None and self.selected_plane != plane)
                    or (self.selected_direction is not None and self.selected_direction != direction)):
                raise ValueError("事件与观测选择不符")
            key = row, plane, direction
            prior, time = previous.get(key, (0, -np.inf))
            if (t <= time or (self.selected_crossing is None and n != prior+1)
                    or (self.selected_crossing is not None and (n != self.selected_crossing or prior))):
                raise ValueError("同粒子同面同向的有效穿面须按时间递增并依次编号")
            previous[key] = n, t

    @property
    def complete(self):
        return all(end.complete for end in self.ends)

    def covers(self, planes):
        """A passive extraction must retain both directions and all crossings."""
        return (self.planes == tuple(planes)
                and (not self.planes or self.directions == (-1, 1) and self.complete)
                and self.selected_plane is self.selected_direction is self.selected_crossing is None)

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
            raise ValueError("观测覆盖不足，记录不完整或有缺测标记")

    def select(self, *, plane, direction, crossing=None):
        index = resolve_plane_index(self.planes, plane)
        if (self.selected_plane is not None and index != self.selected_plane
                or self.selected_direction is not None and direction != self.selected_direction
                or self.selected_crossing is not None and crossing != self.selected_crossing):
            raise ValueError("已选事件不能用于更换观测条件，请从原始结果重新选择")
        direction = integer(direction)
        crossing = None if crossing is None else integer(crossing)
        mask = self._mask(index, direction, crossing)
        columns = ("particle_id", "time_s", "position_m", "velocity_m_s",
                   "plane_index", "direction", "crossing")
        return replace(self, selected_plane=index, selected_direction=direction, selected_crossing=crossing,
                       **{column: getattr(self, column)[mask] for column in columns})

    def event_scope(self):
        """Return the definition shared by every row, including an empty selection."""
        plane = self.selected_plane
        direction = self.selected_direction
        if plane is None and len(self.planes) == 1:
            plane = 0
        if direction is None and len(self.directions) == 1:
            direction = self.directions[0]
        if plane is None or direction is None:
            raise ValueError("须先选定唯一的有效面和方向")
        return self.planes[plane], direction, self.selected_crossing

    def _mask(self, plane, direction, crossing):
        mask = (self.plane_index == plane) & (self.direction == direction)
        if crossing is not None:
            mask &= self.crossing == crossing
        return mask

    def event_rows_in_birth_order(self):
        """Invert the event mapping only for a one-to-one measurement."""
        n = len(self.source.particle_id)
        rows = np.full(n, -1, dtype=np.intp)
        rows[self.parent_rows] = np.arange(len(self.parent_rows))
        if len(self.parent_rows) != n or np.any(rows < 0):
            raise ValueError("逐粒子对照要求每个母粒子恰有一个事件")
        return rows

    def tof_s(self):
        return self.time_s - self.source.time_s[self.parent_rows]
