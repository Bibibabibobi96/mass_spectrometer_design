"""Freely shaped stock or a single equipotential made of distinct conductors."""

from dataclasses import dataclass

from ...fields.wiring import Connection, Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...physics.quantities import real64


@dataclass(frozen=True)
class Part:
    bodies: tuple[Body, ...]
    mechanical: bool = False
    group: str | None = None
    gains: tuple[tuple[str, float], ...] | None = None
    offset_v: float = 0.

    def __post_init__(self):
        bodies = tuple(self.bodies)
        if (not bodies or any(type(b) is not Body for b in bodies)
                or len({b.name for b in bodies}) != len(bodies)):
            raise ValueError("Specify distinct physical bodies")
        object.__setattr__(self, "bodies", bodies)
        object.__setattr__(self, "offset_v", real64(self.offset_v))
        if self.gains is not None:
            rows = tuple((k, real64(v)) for k, v in self.gains)
            if len(dict(rows)) != len(rows):
                raise ValueError("Combine repeated inputs explicitly")
            object.__setattr__(self, "gains", rows)
        if self.group is None:
            if self.gains is not None or self.offset_v:
                raise ValueError("Specify a group before connecting it")
        elif self.mechanical or not self.group.strip():
            raise ValueError("Only a conductor can have a named potential")
        else:
            self.wiring("part")

    @property
    def frames(self):
        return {"origin": Placement(), **{"body_" + b.name: b.placement for b in self.bodies}}

    @property
    def electrodes(self):
        if self.mechanical:
            return ()
        if self.group is None:
            raise ValueError("Missing potential group")
        return tuple(Electrode(b, self.group) for b in self.bodies)

    def wiring(self, instance):
        if self.mechanical:
            return ()
        if self.group is None:
            raise ValueError("Missing potential group")
        gains = ((self.group, 1.),) if self.gains is None else self.gains
        row = Connection(self.offset_v, {(instance, k): gain for k, gain in gains})
        return Wiring({(instance, self.group): row})
