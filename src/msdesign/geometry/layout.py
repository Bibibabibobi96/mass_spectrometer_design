"""Install independent local designs in a common right-handed frame."""

from dataclasses import dataclass, field
from functools import cached_property

from .electrodes import Electrode, ElectrodeSet
from .placement import Placement


@dataclass(frozen=True)
class Instance:
    name: str
    component: object
    placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or not isinstance(self.placement, Placement):
            raise ValueError("安装实例须有非空名称和刚体位姿")

    def installed_electrodes(self):
        for electrode in self.component.electrodes:
            if type(electrode) is not Electrode:
                raise ValueError("电极列表只允许实体电极")
            yield self.name, Electrode(electrode.body.placed(self.placement), electrode.group)

    @property
    def electrode_geometry(self):
        return ElectrodeSet(self.name, tuple(self.installed_electrodes()))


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

    @cached_property
    def electrode_geometry(self):
        return ElectrodeSet(self.name, tuple(item for part in self.instances for item in part.installed_electrodes()))

    def containing(self, world_point_m):
        """Return all hits, including overlapping instances."""
        return tuple((name, e.body.name) for name, e in self.electrode_geometry.members
                     if e.body.contains(world_point_m))
