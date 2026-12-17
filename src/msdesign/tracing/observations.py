"""选择同一份观测中的有效面、方向和过面序号。"""

from dataclasses import dataclass, field, replace

import numpy as np

from ..geometry.shapes import ObservationPlane
from ..particles.release import ParticleRelease, ids, numeric
from ..physics.quantities import boolean, integer
from .terminal import TerminalReason


def resolve_plane_index(planes, plane):
    """Use the same unambiguous plane for a stopping condition and event selection."""
    matching = [index for index, item in enumerate(planes)
                if plane == item or plane == (item.instance, item.name) or plane == item.name]
    if len(matching) != 1:
        raise ValueError("无法唯一确定所选面，请指定实例和面名")
    return matching[0]


@dataclass(frozen=True)
class Observation:
    """Events in the recorded window. complete describes coverage, even at a cutoff.

    source fixes the row order of terminal_reason for final statistics and storage.
    """

    planes: tuple[ObservationPlane, ...]
    directions: tuple[int, ...]
    complete: bool
    particle_id: np.ndarray
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    plane_index: np.ndarray
    direction: np.ndarray
    crossing: np.ndarray
    terminal_reason: tuple[TerminalReason, ...]
    selected_plane: int | None = None
    selected_direction: int | None = None
    selected_crossing: int | None = None
    method: str = "exact"
    source: ParticleRelease | None = field(default=None, kw_only=True, repr=False, compare=False)

    def __post_init__(self):
        planes = tuple(self.planes)
        directions = tuple(map(integer, self.directions))
        object.__setattr__(self, "complete", boolean(self.complete))
        if not planes or len({(p.instance, p.name) for p in planes}) != len(planes):
            raise ValueError("观测面须按实例和面名唯一")
        if not directions or not set(directions) <= {-1, 1}:
            raise ValueError("方向须取 -1 或 +1")
        object.__setattr__(self, "planes", planes)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "terminal_reason", tuple(map(TerminalReason, self.terminal_reason)))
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
                or not set(self.direction) <= {-1, 1} or np.any(self.crossing < 1)):
            raise ValueError("事件面索引、方向或过面序号无效")
        self._validate_selection()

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

    def require_recorded_window(self):
        """Reject known gaps. This does not certify event detection or numerical accuracy."""
        if not self.complete or TerminalReason.DATA_MISSING in self.terminal_reason:
            raise ValueError("观测覆盖不足，记录不完整或有缺测标记")

    def select(self, *, plane, direction, crossing=None):
        index = resolve_plane_index(self.planes, plane)
        if (self.selected_plane is not None and index != self.selected_plane
                or self.selected_direction is not None and direction != self.selected_direction
                or self.selected_crossing is not None and crossing != self.selected_crossing):
            raise ValueError("已选事件不能用于更换观测条件，请从原始结果重新选择")
        selected = replace(self, selected_plane=index, selected_direction=direction,
                           selected_crossing=crossing)
        mask = selected.event_mask()
        columns = ("particle_id", "time_s", "position_m", "velocity_m_s",
                   "plane_index", "direction", "crossing")
        return replace(selected, **{column: getattr(selected, column)[mask] for column in columns})

    def event_mask(self):
        plane = self.selected_plane
        direction = self.selected_direction
        if plane is None and len(self.planes) == 1:
            plane = 0
        if direction is None and len(self.directions) == 1:
            direction = self.directions[0]
        if plane is None or direction is None:
            raise ValueError("须先选定唯一的有效面和方向")
        mask = (self.plane_index == plane) & (self.direction == direction)
        if self.selected_crossing is not None:
            mask &= self.crossing == self.selected_crossing
        mask[mask] = self.planes[plane].contains(self.position_m[mask])
        return mask

    def tof_s(self, source):
        index = parent_indices(source, self)
        return self.time_s - source.time_s[index]


def parent_indices(source, observation, *, require_terminal_order=False):
    """Events carry IDs, but terminal reasons follow the original release order."""
    if observation.source is not None:
        observation.source.require_same_births(source)
    elif require_terminal_order:
        raise ValueError("终态缺少出生母群依据，构造 Observation 时须指定 source")
    if len(observation.terminal_reason) != len(source.particle_id):
        raise ValueError("每个母粒子须有一个终止原因")
    by_id = {particle_id: index for index, particle_id in enumerate(source.particle_id)}
    try:
        index = np.fromiter((by_id[particle_id] for particle_id in observation.particle_id),
                            dtype=np.intp, count=len(observation.particle_id))
    except KeyError as error:
        raise ValueError(f"事件 ID 无法对应母群：{error.args[0]}") from error
    if np.any(observation.time_s < source.time_s[index]):
        raise ValueError("事件早于相应粒子的出生时间")
    return index
