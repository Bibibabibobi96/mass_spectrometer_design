"""Flat collector. The sensitive face is at local z=0 with normal +z."""
from dataclasses import dataclass

from ...fields.wiring import Connection, Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...geometry.solids import Box, Cylinder, half_widths
from ...physics.quantities import real64


@dataclass(frozen=True)
class PlanarCollector:
    suggested_metrics = (
        ("collection", ("incidence_angle", "footprint", "acceptance")),
    )

    plate: Box | Cylinder
    offset_m: float = 0.
    grounded: bool | None = True

    def __post_init__(self):
        if self.grounded is not None and type(self.grounded) is not bool:
            raise ValueError("Specify a grounded or independently driven collector")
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
    def planes(self):
        aperture = (dict(radius_m=self.plate.radius_m) if type(self.plate) is Cylinder
                    else dict(half_widths_m=half_widths(self.plate)))
        return (ObservationPlane.axial("incident", self.offset_m, "detector", **aperture),)

    @property
    def electrodes(self):
        pose = Placement(translation_m=(0., 0., -self.plate.length_m))
        return (Electrode(Body("plate", self.plate, pose), "collector"),)

    def wiring(self, instance):
        if self.grounded is None:
            raise ValueError("Missing collector wiring")
        if not self.grounded:
            return Wiring.direct(instance, ("collector",))
        return Wiring({(instance, "collector"): Connection(0., {})})
