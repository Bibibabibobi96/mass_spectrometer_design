"""A guide and its grounded cylindrical enclosure share a straight beam axis."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from math import hypot

from ....components.multipole import AlongPath, Multipole, Taper
from ....components.part.part import Part
from ....geometry.electrodes import Body
from ....geometry.placement import Placement
from ....geometry.solids import Cylinder, bored
from ....physics.quantities import real64, vector
from ...assembly import Assembly, Mount


_CAP = {"axis_names": lambda _: ("hole_diameter_m", "thickness_m")}


@dataclass(frozen=True)
class ShieldedMultipole:
    guide: Multipole
    inner_diameter_m: float
    wall_m: float
    front_m: float
    back_m: float
    entrance_cap_m: tuple[float, float] | None = field(default=None, metadata=_CAP)
    exit_cap_m: tuple[float, float] | None = field(default=None, metadata=_CAP)

    def __post_init__(self):
        if not isinstance(self.guide, Multipole) or isinstance(self.guide.layout, AlongPath):
            raise ValueError("A cylindrical shield requires a straight guide axis")
        for k in ("inner_diameter_m", "wall_m", "front_m", "back_m"):
            object.__setattr__(self, k, real64(getattr(self, k)))
        radius = self.inner_diameter_m/2
        if min(radius, self.wall_m) <= 0 or min(self.front_m, self.back_m) < 0:
            raise ValueError("Specify a positive shield bore and wall with nonnegative end extensions")
        for k, gap in (("entrance_cap_m", self.front_m), ("exit_cap_m", self.back_m)):
            cap = getattr(self, k)
            if cap is not None:
                hole, thickness = vector(cap, 2)
                if gap <= 0 or not 0 < hole < self.inner_diameter_m or thickness <= 0:
                    raise ValueError("Provide a positive end gap, clear cap bore and positive thickness")
                object.__setattr__(self, k, (hole, thickness))
        if self.radial_gap_m is not None and self.radial_gap_m <= 0:
            raise ValueError("Rod envelope touches the shield")

    @cached_property
    def radial_gap_m(self):
        """Radial clearance of the complete guide, when analytically available."""
        g = self.guide
        if isinstance(g.route, Taper) and not g.changes:
            extent = max(s.aperture_m+2*s.radial_m for s in (g.layout.section(g.start_m), g.layout.section(g.stop_m)))
        elif all(isinstance(b.shape, Cylinder) and b.placement.rotation[2, 2] == 1
                 and not any(b.placement.rotation[2, :2]) for b in g.bodies):
            extent = max(hypot(*b.placement.translation_m[:2])+b.shape.radius_m for b in g.bodies)
        else:
            return None
        return self.inner_diameter_m/2-extent

    @cached_property
    def assembly(self):
        start = self.guide.start_m-self.front_m
        stop = self.guide.stop_m+self.back_m
        outer = self.inner_diameter_m/2+self.wall_m

        def shell(name, diameter, length, z):
            shape = bored(Cylinder(outer, length), Cylinder(diameter/2, length))
            return Body(name, shape, Placement(translation_m=(0., 0., z)))

        bodies = [shell("tube", self.inner_diameter_m, stop-start, start)]
        if self.entrance_cap_m:
            bodies.append(shell("entrance", *self.entrance_cap_m, start-self.entrance_cap_m[1]))
        if self.exit_cap_m:
            bodies.append(shell("exit", *self.exit_cap_m, stop))
        shield = Part(tuple(bodies), group="ground", gains=())
        return Assembly((Mount("guide", self.guide), Mount("shield", shield)))

    def project_geometry(self, project):
        return replace(self, guide=project(self.guide))
