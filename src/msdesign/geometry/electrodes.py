"""Named local bodies and their electrical use. No instrument or software state."""

from dataclasses import dataclass, field, replace

from ..physics.quantities import vector
from .placement import Placement
from .solids import Solid, bounds_m, inside, require_solid


@dataclass(frozen=True)
class Body:
    name: str
    shape: Solid
    placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip() or type(self.placement) is not Placement:
            raise ValueError("实体须有名称和刚体位姿")
        require_solid(self.shape)

    @property
    def bounds_m(self):
        return bounds_m(self.shape, self.placement)

    def contains(self, point_m):
        return bool(inside(self.shape, *self.placement.local_position(vector(point_m, 3))))

    def placed(self, parent):
        return replace(self, placement=parent.compose(self.placement))


@dataclass(frozen=True)
class Electrode:
    body: Body
    group: str

    def __post_init__(self):
        if type(self.body) is not Body or type(self.group) is not str or not self.group.strip():
            raise ValueError("电极须关联一个实体和具名电势组")


@dataclass(frozen=True)
class ElectrodeSet:
    """Installed bodies with instance-local groups, detached from their owners."""
    name: str
    members: tuple[tuple[str, Electrode], ...]

    def __post_init__(self):
        members = tuple((name, e) for name, e in self.members)
        if not members or type(self.name) is not str or not self.name.strip():
            raise ValueError("电极集合须有名称和成员")
        keys = set()
        for instance, electrode in members:
            if type(instance) is not str or not instance.strip() or type(electrode) is not Electrode:
                raise ValueError("须指定实例名和实体电极")
            key = instance, electrode.body.name
            if key in keys:
                raise ValueError(f"电极实体名称重复 {key}")
            keys.add(key)
        object.__setattr__(self, "members", members)

    @classmethod
    def local(cls, name, electrodes):
        return cls(name, tuple((name, e) for e in electrodes))

    @property
    def groups(self):
        return {(name, e.body.name): e.group for name, e in self.members}


def members(geometry):
    """The projection boundary never follows attributes on a design or layout."""
    if type(geometry) is not ElectrodeSet:
        raise TypeError("几何投影只接收独立的 ElectrodeSet")
    return geometry.members
