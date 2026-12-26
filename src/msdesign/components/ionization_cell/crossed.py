"""Open crossed-beam cell. Electron direction +z, extraction direction +x."""
from dataclasses import dataclass, field, fields

from ...fields.gas import GasField
from ...fields.wiring import Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane, box_faces
from ...geometry.solids import Box, Cylinder, bored
from ...physics.quantities import real64, real_fields, vector


@dataclass(frozen=True, kw_only=True)
class CrossedCell:
    geometric_inputs_only = True
    suggested_metrics = (
        ("ionization", ("electron_energy", "overlap", "extraction")),
    )

    @property
    def measurement_sites(self):
        return {"interaction": Section(), "ion_exit": Section(self.frames["extraction"], self.ion_radius_m)}

    half_gap_m: float
    width_m: float = field(metadata={"label": "Electron channel width Y"})
    length_m: float = field(metadata={"label": "Electron channel length Z"})
    repeller_size_m: tuple[float, float] = field(metadata={"hint": "Full repeller lengths [Y, Z]."})
    repeller_thickness_m: float
    extractor_radius_m: float
    extractor_thickness_m: float
    ion_radius_m: float

    @classmethod
    def square(cls, half_gap_m, length_m, thickness_m, ion_radius_m):
        """Initialize matching spans and thicknesses once. Edits remain independent."""
        length_m = real64(length_m)
        return cls(half_gap_m=half_gap_m, width_m=length_m, length_m=length_m,
                   repeller_size_m=(length_m, length_m), repeller_thickness_m=thickness_m,
                   extractor_radius_m=length_m/2, extractor_thickness_m=thickness_m, ion_radius_m=ion_radius_m)

    def __post_init__(self):
        real_fields(self, *(f.name for f in fields(self) if f.name != "repeller_size_m"))
        object.__setattr__(self, "repeller_size_m", vector(self.repeller_size_m, 2))
        if min(self.half_gap_m, self.width_m, self.length_m, self.repeller_thickness_m,
               self.extractor_thickness_m, *self.repeller_size_m) <= 0:
            raise ValueError("Expected positive crossed cell dimensions")
        if not 0 < self.ion_radius_m < self.extractor_radius_m:
            raise ValueError("Ion aperture must fit inside the extractor")

    @property
    def frames(self):
        d = self.length_m/2
        return {"entrance": Placement(translation_m=(0., 0., -d)),
                "exit": Placement(translation_m=(0., 0., d)),
                "extraction": Placement(((0, 0, 1), (1, 0, 0), (0, 1, 0)),
                                        (self.half_gap_m+self.extractor_thickness_m, 0., 0.))}

    @property
    def entrance_face(self):
        return self.frames["entrance"]

    @property
    def exit_face(self):
        return self.frames["exit"]

    @property
    def electrodes(self):
        h, t = self.half_gap_m, self.extractor_thickness_m
        rot = self.frames["extraction"].rotation
        repeller = Body("repeller", Box(*self.repeller_size_m, self.repeller_thickness_m),
                        Placement(rot, (-h-self.repeller_thickness_m, 0., 0.)))
        extractor = Body("extractor", bored(Cylinder(self.extractor_radius_m, t), Cylinder(self.ion_radius_m, t)),
                         Placement(rot, (h, 0., 0.)))
        return tuple(Electrode(b, b.name) for b in (repeller, extractor))

    @property
    def planes(self):
        f = self.frames["extraction"]
        return (ObservationPlane("ion_exit", tuple(f.translation_m), normal=(1., 0., 0.),
                                 radius_m=self.ion_radius_m),
                ObservationPlane.axial("electron_exit", self.length_m/2,
                                       half_widths_m=(self.half_gap_m, self.width_m/2)))

    def wiring(self, instance):
        return Wiring.direct(instance, ("repeller", "extractor"))

    def gas_field(self, gas, *, size_m=None, placement=Placement(), instance="cell"):
        """Fill the channel or prescribe a smaller centered gas box by its full XYZ dimensions."""
        span = (2*self.half_gap_m, self.width_m, self.length_m)
        size = span if size_m is None else vector(size_m, 3)
        if any(not 0 < a <= b for a, b in zip(size, span)):
            raise ValueError("Gas box must fit in the electron channel")
        axes = tuple((-a/2, a/2) for a in size)
        return GasField.uniform((gas,), faces=tuple(box_faces(axes, placement, instance)), zone=instance)
