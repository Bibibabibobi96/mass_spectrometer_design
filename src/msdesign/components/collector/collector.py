"""Planar and recessed collectors. The sensitive face is at local z=0 with normal +z."""
from dataclasses import dataclass, field, replace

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

    def __post_init__(self):
        _ground(self.grounded)
        if type(self.plate) not in (Box, Cylinder):
            raise TypeError("Expected a circular or rectangular collector")
        offset = real64(self.offset_m)
        if offset < 0:
            raise ValueError("Incident plane must be on or in front of the active face")
        object.__setattr__(self, "offset_m", offset)

    @property
    def frames(self):
        return {"active": Placement()}

    @property
    def measurement_sites(self):
        return {"active": Section(self.frames["active"], self.planes[0].radius_m)}

    @property
    def planes(self):
        aperture = (dict(radius_m=self.plate.radius_m) if type(self.plate) is Cylinder
                    else dict(half_widths_m=half_widths(self.plate)))
        return (ObservationPlane.axial("incident", self.offset_m, "detector", **aperture),)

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


@dataclass(frozen=True)
class FaradayCup:
    """Blind cavity. Each (depth, radius) pair defines a station from the mouth in -z."""
    outer_radius_m: float
    length_m: float
    cavity_m: tuple[tuple[float, float], ...] = field(metadata={"sweep": lambda _, path: path != (0, 0)})
    grounded: bool | None = False

    @classmethod
    def cylindrical(cls, radius_m, depth_m, *, wall_m, floor_m, grounded=False):
        return cls(real64(radius_m)+real64(wall_m), real64(depth_m)+real64(floor_m),
                   ((0., radius_m), (depth_m, radius_m)), grounded)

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
