"""Open crossed-beam cell. Electron direction +z, extraction direction +x."""
from dataclasses import dataclass, fields

from ...fields.gas import GasField
from ...fields.wiring import Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane, box_faces
from ...geometry.solids import Box, Cylinder, bored
from ...physics.quantities import real64


@dataclass(frozen=True)
class CrossedCell:
    geometric_inputs_only = True
    suggested_metrics = (
        ("ionization", ("electron_energy", "overlap", "extraction")),
    )

    @property
    def measurement_sites(self):
        return {"interaction": Section(), "ion_exit": Section(self.frames["extraction"], self.ion_radius_m)}

    half_gap_m: float
    length_m: float
    thickness_m: float
    ion_radius_m: float

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, real64(getattr(self, f.name)))
        if min(self.half_gap_m, self.thickness_m) <= 0 or not 0 < self.ion_radius_m < self.length_m/2:
            raise ValueError("Invalid extraction gap, aperture or plate dimensions")

    @property
    def frames(self):
        d = self.length_m/2
        return {"entrance": Placement(translation_m=(0., 0., -d)),
                "exit": Placement(translation_m=(0., 0., d)),
                "extraction": Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)),
                                        (self.half_gap_m+self.thickness_m, 0., 0.))}

    @property
    def entrance_face(self):
        return self.frames["entrance"]

    @property
    def exit_face(self):
        return self.frames["exit"]

    @property
    def electrodes(self):
        h, t, d = self.half_gap_m, self.thickness_m, self.length_m
        rot = self.frames["extraction"].rotation
        repeller = Body("repeller", Box(d, d, t), Placement(rot, (-h-t, 0., 0.)))
        extractor = Body("extractor", bored(Cylinder(d/2, t), Cylinder(self.ion_radius_m, t)),
                         Placement(rot, (h, 0., 0.)))
        return tuple(Electrode(b, b.name) for b in (repeller, extractor))

    @property
    def planes(self):
        f = self.frames["extraction"]
        return (ObservationPlane("ion_exit", tuple(f.translation_m), normal=(1., 0., 0.),
                                 radius_m=self.ion_radius_m),
                ObservationPlane.axial("electron_exit", self.length_m/2,
                                       half_widths_m=(self.half_gap_m, self.length_m/2)))

    def wiring(self, instance):
        return Wiring.direct(instance, ("repeller", "extractor"))

    def gas_field(self, gas, *, placement=Placement(), instance="cell"):
        """Explicit box of gas. This boundary is neither metal nor an ionization contour."""
        axes = tuple((-a, a) for a in (self.half_gap_m, self.length_m/2, self.length_m/2))
        return GasField.uniform((gas,), faces=tuple(box_faces(axes, placement, instance)), zone=instance)
