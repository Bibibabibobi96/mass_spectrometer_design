"""Fixed open ends and the bore in tube coordinates."""

from dataclasses import dataclass, fields

from ...fields.gas import GasField
from ...fields.wiring import Wiring
from ...geometry.shapes import ObservationPlane, cylinder_faces
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.solids import Cylinder, bored
from ...physics.quantities import real64


@dataclass(frozen=True)
class AperturedTube:
    geometric_inputs_only = True
    suggested_metrics = (
        ("ionization", ("electron_energy", "overlap", "extraction")),
    )

    @property
    def measurement_sites(self):
        return {"interaction": Section(Placement(translation_m=(0., 0., self.length_m/2)), self.bore_radius_m)}

    length_m: float = 0.1
    bore_radius_m: float = 0.005
    thickness_m: float = 0.001
    aperture_radius_m: float = 0.002

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, real64(getattr(self, f.name)))
        if not (0 < self.aperture_radius_m < self.bore_radius_m and 0 < self.thickness_m < self.length_m):
            raise ValueError("Invalid bore, aperture or plate dimensions")

    @property
    def electrodes(self):
        plate = bored(Cylinder(self.bore_radius_m, self.thickness_m),
                      Cylinder(self.aperture_radius_m, self.thickness_m))
        return tuple(Electrode(Body(name, plate, Placement(translation_m=(0., 0., z))), name)
                     for name, z in (("cathode", -self.thickness_m), ("anode", self.length_m)))

    @property
    def frames(self):
        return {"entrance": Placement(), "exit": Placement(translation_m=(0., 0., self.length_m))}

    @property
    def entrance_face(self):
        return Placement(translation_m=(0., 0., -self.thickness_m))

    @property
    def exit_face(self):
        return Placement(translation_m=(0., 0., self.length_m+self.thickness_m))

    @property
    def planes(self):
        return tuple(ObservationPlane.axial(k, p.translation_m[2], radius_m=self.aperture_radius_m)
                     for k, p in self.frames.items())

    def wiring(self, instance):
        return Wiring.direct(instance, ("cathode", "anode"))

    def gas_field(self, gas, *, placement=Placement(), instance="tube"):
        """Only the prescribed bore. Exterior conditions belong to the caller."""
        base = ObservationPlane.axial("bore", 0., radius_m=self.bore_radius_m).placed(placement, instance=instance)
        return GasField.uniform((gas,), faces=cylinder_faces(base, self.length_m), zone=instance)
