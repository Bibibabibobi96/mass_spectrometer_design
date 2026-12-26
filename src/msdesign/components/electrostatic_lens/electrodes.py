"""Finite round electrodes in local +z order. Potential groups describe fixed ties."""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from ...fields.accuracy import Refinement, Resolution
from ...fields.wiring import Wiring
from ...geometry.curves import Path
from ...geometry.electrodes import Body, Electrode
from ...geometry.extent import Extent
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...geometry.solids import Cylinder, Revolve, bored
from ...geometry.stack import stack_positions, StackFace
from ...physics.quantities import integer, real64, vector


@dataclass(frozen=True)
class Ring:
    """Axial stations (z, inner radius, outer radius) joined by straight generators."""
    name: str
    group: str | None
    sections_m: tuple[tuple[float, float, float], ...]

    @classmethod
    def tube(cls, name, group, *, bore_m, outer_m, start_m, stop_m):
        return Tube(name, group, bore_m, stop_m-start_m, start_m, outer_m=outer_m)

    def __post_init__(self):
        sections = tuple(vector(s, 3) for s in self.sections_m)
        if (len(sections) < 2 or any(not 0 < r < outer for _, r, outer in sections)
                or any(a[0] >= b[0] for a, b in zip(sections, sections[1:]))):
            raise ValueError("Specify ordered axial sections with a positive bore and wall")
        if not all(isinstance(s, str) and s.strip() == s and s for s in
                   ((self.name,) if self.group is None else (self.name, self.group))):
            raise ValueError("Specify electrode name and potential group")
        object.__setattr__(self, "sections_m", sections)

    @property
    def body(self):
        sections = self.sections_m
        z, r, outer = sections[0]
        if all(s[1:] == (r, outer) for s in sections):
            length = sections[-1][0]-z
            shape = bored(Cylinder(outer, length), Cylinder(r, length))
            body = Body(self.name, shape, Placement(translation_m=(0., 0., z)))
        else:
            profile = [(a, z) for z, a, _ in sections] + [(b, z) for z, _, b in reversed(sections)]
            body = Body(self.name, Revolve(Path.polygon(*profile)))
        return body

    @property
    def electrode(self):
        return Electrode(self.body, self.group)

    def project_geometry(self, project):
        return replace(self, group=None)


@dataclass(frozen=True)
class Tube:
    """Constant or tapered bore. Choose fixed outer radii or a constant radial wall."""
    name: str
    group: str | None
    bore_m: float
    length_m: float
    start_m: float | None = None
    outer_m: float | None = None
    wall_m: float | None = None
    exit_bore_m: float | None = None
    exit_outer_m: float | None = None

    def __post_init__(self):
        for k in ("bore_m", "length_m", "start_m", "outer_m", "wall_m", "exit_bore_m", "exit_outer_m"):
            if getattr(self, k) is not None:
                object.__setattr__(self, k, real64(getattr(self, k)))
        if (self.outer_m is None) == (self.wall_m is None) or self.wall_m is not None and self.exit_outer_m is not None:
            raise ValueError("Choose outer radius or constant wall thickness")
        self.at(self.start_m if self.start_m is not None else 0.)

    def at(self, start_m):
        a, b = self.bore_m, self.exit_bore_m if self.exit_bore_m is not None else self.bore_m
        c, d = self.outer_m, self.exit_outer_m if self.exit_outer_m is not None else self.outer_m
        if self.wall_m is not None:
            c, d = a+self.wall_m, b+self.wall_m
        return Ring(self.name, self.group, ((start_m, a, c), (start_m+self.length_m, b, d)))

    def project_geometry(self, project):
        return replace(self, group=None)


@dataclass(frozen=True)
class RoundLens:
    suggested_metrics = (
        ("lens", ("axis_potential", "axial_gradient", "focal_shift", "aperture")),
    )

    rings: tuple[Ring | Tube, ...] = field(metadata={"axis_names": lambda rows: (r.name for r in rows)})
    gaps_m: tuple[float | None, ...] = field(default=(), metadata={
        "axis_keys": lambda lens: (f"{a.name}/{b.name}" for a, b in zip(lens.rings, lens.rings[1:]))
        if lens.gaps_m else ()})
    anchor: str | None = None
    face: StackFace = "front"
    length_m: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "rings", tuple(self.rings))
        object.__setattr__(self, "gaps_m", tuple(None if g is None else real64(g) for g in self.gaps_m))
        if self.length_m is not None:
            object.__setattr__(self, "length_m", real64(self.length_m))
        if not self.rings or len({r.name for r in self.rings}) != len(self.rings):
            raise ValueError("Specify distinct named rings")
        if any(a.sections_m[-1][0] >= b.sections_m[0][0] for a, b in zip(self.positioned, self.positioned[1:])):
            raise ValueError("Rings must be ordered with positive insulating gaps")

    @cached_property
    def positioned(self):
        if self.anchor is None:
            if self.gaps_m or self.length_m is not None or self.face != "front" or any(
                    type(r) is not Ring and (type(r) is not Tube or r.start_m is None) for r in self.rings):
                raise ValueError("Specify absolute sections or an anchored tube stack")
            return tuple(r if isinstance(r, Ring) else r.at(r.start_m) for r in self.rings)
        if any(type(r) is not Tube or r.start_m is not None for r in self.rings):
            raise ValueError("An anchored stack positions its tubes from their lengths and gaps")
        starts, _ = stack_positions([r.length_m for r in self.rings], self.gaps_m,
                                    anchor=[r.name for r in self.rings].index(self.anchor),
                                    face=self.face, length_m=self.length_m)
        return tuple(r.at(z) for r, z in zip(self.rings, starts))

    @property
    def bodies(self):
        return tuple(r.body for r in self.positioned)

    @property
    def electrodes(self):
        return tuple(r.electrode for r in self.positioned)

    def wiring(self, instance):
        if any(r.group is None for r in self.positioned):
            raise ValueError("Missing lens connections")
        return Wiring.direct(instance, dict.fromkeys(r.group for r in self.positioned))

    @property
    def planes(self):
        return tuple(ObservationPlane.axial(name, z, radius_m=bore) for name, (z, bore, _) in (
            ("entrance", self.positioned[0].sections_m[0]), ("exit", self.positioned[-1].sections_m[-1])))

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in self.planes}

    @property
    def measurement_sites(self):
        result = {}
        for ring in self.positioned:
            z, bore, _ = np.array(ring.sections_m).T
            mid = (z[0]+z[-1])/2
            result["ring", ring.name] = Section(Placement(translation_m=(0., 0., mid)), np.interp(mid, z, bore))
        for a, b in zip(self.positioned, self.positioned[1:]):
            mid = (a.sections_m[-1][0]+b.sections_m[0][0])/2
            result["gap", a.name, b.name] = Section(Placement(translation_m=(0., 0., mid)))
        return result

    def refinements(self, *, divisions, fringe_m):
        n, fringe = integer(divisions), real64(fringe_m)
        if n < 1 or fringe < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        z, bore, outer = np.array([s for r in self.positioned for s in r.sections_m]).T
        h = min(min(bore), min(outer-bore), min(np.diff(z)))/n
        a = max(outer)
        extent = Extent((-a, -a, z[0]-fringe), (a, a, z[-1]+fringe))
        return (Refinement(("local", "rings"), extent, Resolution.isotropic(h)),)

    def project_geometry(self, project):
        return replace(self, rings=tuple(project(r) for r in self.rings))
