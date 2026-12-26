"""Planar and recessed collectors. The sensitive face is at local z=0 with normal +z."""
from dataclasses import dataclass, field, replace

import numpy as np

from ...fields.wiring import Connection, Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...geometry.solids import Boolean, Box, Cylinder, Frustum, Moved, half_widths
from ...physics.quantities import real64, real_fields, vector


@dataclass(frozen=True)
class PlanarCollector:
    suggested_metrics = (
        ("collection", ("incidence_angle", "footprint", "acceptance")),
    )

    plate: Box | Cylinder
    offset_m: float = 0.
    grounded: bool | None = True
    active: ObservationPlane | None = field(default=None, metadata={
        "sweep": lambda p, path: path[:1] == ("center_m",) and path[1] < 2 or
        path[0] in (("radius_m", "inner_radius_m") if p.active.radius_m else ("half_widths_m",))})

    def __post_init__(self):
        _ground(self.grounded)
        if type(self.plate) not in (Box, Cylinder):
            raise TypeError("Expected a circular or rectangular collector")
        offset = real64(self.offset_m)
        if offset < 0:
            raise ValueError("Incident plane must be on or in front of the active face")
        object.__setattr__(self, "offset_m", offset)
        if (a := self.active) is None:
            return
        if type(a) is not ObservationPlane or a.center_m[2] or a.normal != (0., 0., 1.):
            raise ValueError("Specify an active area on the collector face")
        center = np.array(a.center_m[:2])
        if a.half_widths_m:
            x, y = a.half_widths_m
            points = a.placement.position([(u, v, 0.) for u in (-x, x) for v in (-y, y)])[:, :2]
            margin = 0.
        elif a.radius_m is not None:
            points, margin = center, a.radius_m
        else:
            raise ValueError("Specify a finite active area")
        outside = (np.any(np.linalg.norm(points, axis=-1)+margin > self.plate.radius_m)
                   if isinstance(self.plate, Cylinder) else np.any(abs(points)+margin > half_widths(self.plate)))
        if outside:
            raise ValueError("Active area must fit on the physical collector face")

    @property
    def sensitive(self):
        if self.active is not None:
            return self.active
        aperture = (dict(radius_m=self.plate.radius_m) if type(self.plate) is Cylinder
                    else dict(half_widths_m=half_widths(self.plate)))
        return ObservationPlane.axial("active", 0., **aperture)

    @property
    def frames(self):
        a = self.sensitive
        return {"face": Placement(), "active": a.placement if a.width_axis else Placement(translation_m=a.center_m)}

    @property
    def measurement_sites(self):
        return {"active": Section.from_plane(self.sensitive, self.frames["active"])}

    @property
    def planes(self):
        a = self.sensitive
        return (replace(a, name="incident", instance="detector", center_m=(*a.center_m[:2], self.offset_m)),)

    @property
    def electrodes(self):
        pose = Placement(translation_m=(0., 0., -self.plate.length_m))
        return (Electrode(Body("plate", self.plate, pose), "collector"),)

    def wiring(self, instance):
        return _wiring(instance, self.grounded)

    def project_geometry(self, project):
        return replace(self, grounded=None)


def _ground(grounded):
    if grounded is not None and type(grounded) is not bool:
        raise ValueError("Specify a grounded or independently driven collector")


def _wiring(instance, grounded):
    if grounded is None:
        raise ValueError("Missing collector wiring")
    if not grounded:
        return Wiring.direct(instance, ("collector",))
    return Wiring({(instance, "collector"): Connection(0., {})})


class _Cup:
    @property
    def frames(self):
        return {"mouth": Placement(), "floor": Placement(translation_m=(0., 0., -self.cavity_m[-1][0]))}

    @property
    def measurement_sites(self):
        return {"floor": Section(self.frames["floor"], self.cavity_m[-1][1])}

    @property
    def planes(self):
        return (ObservationPlane.axial("mouth", 0., "collector", radius_m=self.cavity_m[0][1]),)

    @property
    def electrodes(self):
        cuts = []
        for (a, r), (b, s) in zip(self.cavity_m, self.cavity_m[1:]):
            if b > a:
                piece = Cylinder(r, b-a) if r == s else Frustum(s, r, b-a)
                cuts.append(Moved(piece, Placement(translation_m=(0., 0., self.length_m-b))))
        shape = Boolean("difference", Cylinder(self.outer_radius_m, self.length_m), tuple(cuts))
        body = Body("cup", shape, Placement(translation_m=(0., 0., -self.length_m)))
        return (Electrode(body, "collector"),)

    def wiring(self, instance):
        return _wiring(instance, self.grounded)

    def project_geometry(self, project):
        return replace(self, grounded=None)


@dataclass(frozen=True)
class CylindricalCup(_Cup):
    """Changing bore or depth preserves both wall and floor thickness."""
    radius_m: float
    depth_m: float
    wall_m: float
    floor_m: float
    grounded: bool | None = False

    def __post_init__(self):
        _ground(self.grounded)
        real_fields(self, "radius_m", "depth_m", "wall_m", "floor_m")
        if min(self.radius_m, self.depth_m, self.wall_m, self.floor_m) <= 0:
            raise ValueError("A cylindrical cup requires positive radius, depth, wall and floor")

    @property
    def outer_radius_m(self):
        return self.radius_m+self.wall_m

    @property
    def length_m(self):
        return self.depth_m+self.floor_m

    @property
    def cavity_m(self):
        return ((0., self.radius_m), (self.depth_m, self.radius_m))


@dataclass(frozen=True)
class FaradayCup(_Cup):
    """Blind cavity. Each (depth, radius) pair defines a station from the mouth in -z."""
    outer_radius_m: float
    length_m: float
    cavity_m: tuple[tuple[float, float], ...] = field(metadata={"sweep": lambda _, path: path != (0, 0)})
    grounded: bool | None = False

    @staticmethod
    def cylindrical(radius_m, depth_m, *, wall_m, floor_m, grounded=False):
        return CylindricalCup(radius_m, depth_m, wall_m, floor_m, grounded)

    def __post_init__(self):
        _ground(self.grounded)
        real_fields(self, "length_m", "outer_radius_m")
        rows = tuple(vector(p, 2) for p in self.cavity_m)
        if (len(rows) < 2 or rows[0][0] != 0 or rows[-1][0] >= self.length_m
                or any(not 0 < r < self.outer_radius_m for _, r in rows)
                or any(a > b or (a == b and (r == s or not 0 < a < rows[-1][0]))
                       for (a, r), (b, s) in zip(rows, rows[1:]))
                or any(a[0] == c[0] for a, c in zip(rows, rows[2:]))):
            raise ValueError("Cup needs an ordered open mouth, positive cavity, wall and closed floor")
        object.__setattr__(self, "cavity_m", rows)
