"""Install independent local designs in a common right-handed frame."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property

from .electrodes import Electrode, ElectrodeSet
from .placement import Placement
from .shapes import ObservationPlane


@dataclass(frozen=True)
class Instance:
    name: str
    placement: Placement = field(default_factory=Placement)
    electrodes: tuple[Electrode, ...] = field(default=(), kw_only=True)
    planes: tuple[ObservationPlane, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or not isinstance(self.placement, Placement):
            raise ValueError("安装实例须有非空名称和刚体位姿")

        electrodes, planes = tuple(self.electrodes), tuple(self.planes)
        if any(type(e) is not Electrode for e in electrodes):
            raise ValueError("电极列表只允许实体电极")
        if any(type(p) is not ObservationPlane for p in planes):
            raise ValueError("面列表只允许独立观测面")
        object.__setattr__(self, "electrodes", electrodes)
        object.__setattr__(self, "planes", planes)

    def installed_electrodes(self):
        for electrode in self.electrodes:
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
        if not parts or not all(type(part) is Instance for part in parts):
            raise ValueError("装配须有安装实例")
        if len({part.name for part in parts}) != len(parts):
            raise ValueError("装配须有实例且实例名唯一")
        object.__setattr__(self, "instances", parts)

    def mounted(self, placement: Placement, *, ids: Mapping[str, str]) -> tuple[Instance, ...]:
        """Flatten one copy. Bind every leaf explicitly, independently of display or traversal order."""
        if (type(placement) is not Placement or not isinstance(ids, Mapping)
                or set(ids) != {part.name for part in self.instances}):
            raise ValueError("重复安装须指定父位姿及每个子实例的新身份")
        installed = tuple(replace(part, name=ids[part.name], placement=placement.compose(part.placement))
                          for part in self.instances)
        if len({part.name for part in installed}) != len(installed):
            raise ValueError("重复安装的实例身份冲突")
        return installed

    def instance(self, name: str) -> Instance:
        for part in self.instances:
            if part.name == name:
                return part
        raise KeyError(name)

    @cached_property
    def planes(self):
        planes = tuple(p.placed(part.placement, instance=part.name)
                       for part in self.instances for p in part.planes)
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
