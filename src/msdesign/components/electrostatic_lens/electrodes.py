"""Finite round electrodes in local +z order. Potential groups describe fixed ties."""

from dataclasses import dataclass, field, replace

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
from ...physics.quantities import integer, real64, vector


@dataclass(frozen=True)
class Ring:
    """Axial stations (z, inner radius, outer radius) joined by straight generators."""
    name: str
    group: str | None
    sections_m: tuple[tuple[float, float, float], ...]

    @classmethod
    def tube(cls, name, group, *, bore_m, outer_m, start_m, stop_m):
        return cls(name, group, ((start_m, bore_m, outer_m), (stop_m, bore_m, outer_m)))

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
class RoundLens:
    suggested_metrics = (
        ("lens", ("axis_potential", "axial_gradient", "focal_shift", "aperture")),
    )

    rings: tuple[Ring, ...] = field(metadata={"axis_names": lambda rows: (r.name for r in rows)})

    def __post_init__(self):
        rings = tuple(self.rings)
        if not rings or any(type(r) is not Ring for r in rings) or len({r.name for r in rings}) != len(rings):
            raise ValueError("Specify distinct named rings")
        if any(a.sections_m[-1][0] >= b.sections_m[0][0] for a, b in zip(rings, rings[1:])):
            raise ValueError("Rings must be ordered with positive insulating gaps")
        object.__setattr__(self, "rings", rings)

    @property
    def bodies(self):
        return tuple(r.body for r in self.rings)

    @property
    def electrodes(self):
        return tuple(r.electrode for r in self.rings)

    def wiring(self, instance):
        if any(r.group is None for r in self.rings):
            raise ValueError("Missing lens connections")
        return Wiring.direct(instance, dict.fromkeys(r.group for r in self.rings))

    @property
    def planes(self):
        return tuple(ObservationPlane.axial(name, z, radius_m=bore) for name, (z, bore, _) in (
            ("entrance", self.rings[0].sections_m[0]), ("exit", self.rings[-1].sections_m[-1])))

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in self.planes}

    @property
    def measurement_sites(self):
        result = {}
        for ring in self.rings:
            z, bore, _ = np.array(ring.sections_m).T
            mid = (z[0]+z[-1])/2
            result["ring", ring.name] = Section(Placement(translation_m=(0., 0., mid)), np.interp(mid, z, bore))
        for a, b in zip(self.rings, self.rings[1:]):
            mid = (a.sections_m[-1][0]+b.sections_m[0][0])/2
            result["gap", a.name, b.name] = Section(Placement(translation_m=(0., 0., mid)))
        return result

    def refinements(self, *, divisions, fringe_m):
        n, fringe = integer(divisions), real64(fringe_m)
        if n < 1 or fringe < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        z, bore, outer = np.array([s for r in self.rings for s in r.sections_m]).T
        h = min(min(bore), min(outer-bore), min(np.diff(z)))/n
        a = max(outer)
        extent = Extent((-a, -a, z[0]-fringe), (a, a, z[-1]+fringe))
        return (Refinement(("local", "rings"), extent, Resolution.isotropic(h)),)

    def project_geometry(self, project):
        return replace(self, rings=tuple(project(r) for r in self.rings))
