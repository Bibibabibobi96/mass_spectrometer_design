"""Circular collector in a local frame with the incident face at z = 0."""

from dataclasses import dataclass

from ...fields.wiring import Connection, Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...geometry.solids import Cylinder
from ...physics.quantities import real64


@dataclass(frozen=True)
class DiskDetector:
    radius_m: float
    thickness_m: float

    def __post_init__(self):
        for name in ("radius_m", "thickness_m"):
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError("Detector dimensions must be positive")
            object.__setattr__(self, name, value)

    @property
    def planes(self):
        return (ObservationPlane.axial("incident", 0., "detector", radius_m=self.radius_m),)

    @property
    def electrodes(self):
        pose = Placement(translation_m=(0., 0., -self.thickness_m))
        return (Electrode(Body("plate", Cylinder(self.radius_m, self.thickness_m), pose), "collector"),)

    def wiring(self, instance):
        return Wiring({(instance, "collector"): Connection(0., {})})
