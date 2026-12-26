"""Stock, a common equipotential, or one body with a prescribed axial potential."""

from dataclasses import dataclass, field

from ...fields.wiring import Connection, Wiring
from ...geometry.electrodes import AxialPotential, Body, Electrode
from ...geometry.placement import Placement
from ...physics.quantities import real64


@dataclass(frozen=True)
class Part:
    """Address stock by body name and gain by supply. A direct supply alias has fixed gain."""
    planes = ()
    bodies: tuple[Body, ...] = field(metadata={"axis_names": lambda rows: (b.name for b in rows)})
    mechanical: bool = False
    group: str | AxialPotential | None = None
    gains: tuple[tuple[str, float], ...] | None = field(default=None, metadata={
        "axis_names": lambda rows: ((key, ("input", "gain")) for key, _ in rows or ()), "unit": "1",
        "sweep": lambda part, path: part.gains[path[0]][0] != part.group})
    offset_v: float = 0.

    def inactive_inputs(self):
        return set() if isinstance(self.group, str) else {"offset_v", "gains"}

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
        elif isinstance(self.group, AxialPotential):
            if self.mechanical or len(bodies) != 1 or self.gains is not None or self.offset_v:
                raise ValueError("Connect both terminals of one graded body directly")
            self.group.depth(bodies[0])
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
        if isinstance(self.group, AxialPotential):
            return Wiring.direct(instance, (self.group.front, self.group.back))
        gains = ((self.group, 1.),) if self.gains is None else self.gains
        row = Connection(self.offset_v, {(instance, k): gain for k, gain in gains})
        return Wiring({(instance, self.group): row})

    def project_geometry(self, project):
        return Part(self.bodies, mechanical=self.mechanical)
