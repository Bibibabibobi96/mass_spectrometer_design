"""Install independent local designs in a common right-handed frame."""

from dataclasses import dataclass, field
from functools import cached_property

from .electrodes import Electrode
from .placement import Placement


@dataclass(frozen=True)
class Instance:
    name: str
    component: object
    placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or not isinstance(self.placement, Placement):
            raise ValueError("安装实例须有非空名称和刚体位姿")

    @cached_property
    def electrodes(self):
        bodies = tuple(self.component.electrodes)
        if not all(isinstance(body, Electrode) for body in bodies):
            raise ValueError(f"{self.name} 的电极列表只允许实体电极")
        if len({body.name for body in bodies}) != len(bodies):
            raise ValueError(f"{self.name} 内电极实体名称重复")
        return bodies


@dataclass(frozen=True)
class Layout:
    name: str
    instances: tuple[Instance, ...]

    def __post_init__(self):
        parts = tuple(self.instances)
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("装配名称须为非空字符串")
        if not parts or not all(isinstance(part, Instance) for part in parts):
            raise ValueError("装配须有安装实例")
        if len({part.name for part in parts}) != len(parts):
            raise ValueError("装配须有实例且实例名唯一")
        object.__setattr__(self, "instances", parts)

    @cached_property
    def planes(self):
        planes = tuple(p.placed(part.placement, instance=part.name)
                       for part in self.instances for p in part.component.planes)
        if len({p.key for p in planes}) != len(planes):
            raise ValueError("实例内观测面名称重复")
        return planes

    def containing(self, world_point_m):
        """Return every solid containing the point, including overlapping instances."""
        hits = []
        for part in self.instances:
            local = part.placement.local_position(world_point_m)
            hits.extend((part.name, body.name) for body in part.electrodes if body.contains(local))
        return tuple(hits)

    def translated_electrodes(self):
        """Only for backends that require the same axes as the local extrusions."""
        for part in self.instances:
            shift = part.placement.require_translation()
            for body in part.electrodes:
                yield part.name, body.translated(shift)
