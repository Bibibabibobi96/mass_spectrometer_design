"""Grounded enclosure of the coaxial design, measured from the outer rear face."""

from dataclasses import dataclass

from ....fields.wiring import Connection, Wiring
from ....geometry.electrodes import Body, Electrode
from ....geometry.placement import Placement
from ....geometry.solids import Cylinder, bored
from ....physics.quantities import real64


@dataclass(frozen=True)
class FlightTube:
    geometric_inputs_only = True
    radius_m: float
    wall_m: float
    cap_m: float
    length_m: float
    planes = ()

    def __post_init__(self):
        for name in ("radius_m", "wall_m", "cap_m", "length_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if min(self.radius_m, self.wall_m, self.cap_m, self.length_m - 2*self.cap_m) <= 0:
            raise ValueError("Flight tube needs positive dimensions and an open interior")

    @property
    def electrodes(self):
        outer = self.radius_m + self.wall_m
        cap = Cylinder(outer, self.cap_m)
        length = self.length_m - 2*self.cap_m
        wall = bored(Cylinder(outer, length), Cylinder(self.radius_m, length))
        return tuple(Electrode(Body(name, shape, Placement(translation_m=(0., 0., z))), "ground")
                     for name, shape, z in (("rear_cap", cap, 0.), ("wall", wall, self.cap_m),
                                            ("front_cap", cap, self.length_m-self.cap_m)))

    def wiring(self, instance):
        return Wiring({(instance, "ground"): Connection(0., {})})
