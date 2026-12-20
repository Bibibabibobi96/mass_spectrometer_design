"""Prescribed uses of a surface. Observation and stop requests are independent."""

from dataclasses import dataclass

from ..geometry.electrodes import Body, members
from ..geometry.material import supporting_faces
from ..geometry.shapes import ObservationPlane, Surface
from ..physics.quantities import boolean, real64
from .terminal import BoundaryKind, Loss, StopReason, boundary_key


@dataclass(frozen=True)
class Wall:
    surface: Surface
    kind: BoundaryKind
    action: str
    outside_aperture: bool = False
    body: Body | None = None
    instance: str | None = None

    @classmethod
    def on_body(cls, instance, body, *, kind, action):
        """One physical rule for all exposed surfaces of an installed solid."""
        return tuple(cls(face, kind, action, body=body, instance=instance)
                     for face in supporting_faces(body))

    @property
    def target(self):
        return (self.instance, self.body.name) if self.body else self.surface.key

    def __post_init__(self):
        if self.body is not None or self.instance is not None:
            if not isinstance(self.body, Body) or self.outside_aperture:
                raise ValueError("实体接触须给出安装后的完整形体")
            boundary_key(self.target)
        if not isinstance(self.surface, Surface) or self.action not in ("absorb", "reflect", "stop"):
            raise ValueError("壁面须指定作用面与吸收、镜面反射或接触停止")
        object.__setattr__(self, "kind", BoundaryKind(self.kind))
        if self.kind not in (BoundaryKind.ELECTRODE, BoundaryKind.WALL):
            raise ValueError("须指定电极或壁面")
        if boolean(self.outside_aperture) and (not isinstance(self.surface, ObservationPlane) or
                self.surface.radius_m is None and self.surface.half_widths_m is None):
            raise ValueError("孔外接触须有明确开口")


def electrode_walls(geometry, *, action):
    return tuple(w for instance, electrode in members(geometry)
                 for w in Wall.on_body(instance, electrode.body, kind=BoundaryKind.ELECTRODE, action=action))


@dataclass(frozen=True)
class PotentialStep:
    surface: ObservationPlane
    delta_v: float

    def __post_init__(self):
        if type(self.surface) is not ObservationPlane:
            raise ValueError("电势阶跃须有定向平面")
        object.__setattr__(self, "delta_v", real64(self.delta_v))


@dataclass(frozen=True)
class Limit:
    """Outward crossing stops the calculation, with optional explicit aperture loss."""
    surface: Surface
    reason: StopReason = StopReason.DOMAIN_EXIT
    loss: Loss | None = None

    def __post_init__(self):
        object.__setattr__(self, "reason", StopReason(self.reason))
        if not isinstance(self.surface, Surface) or self.reason not in (StopReason.DOMAIN_EXIT, StopReason.APERTURE):
            raise ValueError("限制面须指定离域或孔径停止")
        if self.loss is not None and (self.loss is not Loss.APERTURE or self.reason is not StopReason.APERTURE):
            raise ValueError("只有显式孔径限制可以指定孔径损失")
