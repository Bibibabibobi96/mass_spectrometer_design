"""Wehnelt optics with either a dedicated or an externally supplied anode."""
from dataclasses import dataclass, fields

from ...fields.wiring import Wiring
from ...geometry.curves import Path
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...geometry.solids import Revolve
from ...physics.quantities import real64


@dataclass(frozen=True)
class Anode:
    geometric_inputs_only = True
    gap_m: float = 0.012
    radius_m: float = 0.008
    aperture_m: float = 0.0015
    thickness_m: float = 0.001

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, real64(getattr(self, f.name)))
        if not (0 < self.aperture_m < self.radius_m and min(self.gap_m, self.thickness_m) > 0):
            raise ValueError("Invalid anode size or gap")


@dataclass(frozen=True)
class WehneltOptics:
    geometric_inputs_only = True
    suggested_metrics = (
        ("electron_optics", ("axis_potential", "convergence", "aperture")),
    )

    skirt_m: float = 0.0005
    cavity_reference_m: float = 0.001
    cavity_gap_m: float = 0.0005
    front_wall_m: float = 0.0005
    cavity_radius_m: float = 0.0015
    wehnelt_radius_m: float = 0.004
    wehnelt_aperture_m: float = 0.001
    chamfer_m: float = 0.0001
    anode: Anode | None = Anode()

    def __post_init__(self):
        for f in fields(self):
            if f.name != "anode":
                value = real64(getattr(self, f.name))
                if value <= 0:
                    raise ValueError("Expected positive cup dimensions")
                object.__setattr__(self, f.name, value)
        if not self.wehnelt_aperture_m < self.cavity_radius_m < self.wehnelt_radius_m:
            raise ValueError("Invalid Wehnelt radii")
        if self.anode is not None and type(self.anode) is not Anode:
            raise ValueError("Specify a dedicated anode or None")

    @property
    def ceiling_m(self):
        return self.cavity_reference_m + self.cavity_gap_m

    @property
    def top_m(self):
        return self.ceiling_m + self.front_wall_m

    @property
    def frames(self):
        return {p.name: Placement(translation_m=(0., 0., p.z_m)) for p in self.planes}

    @property
    def planes(self):
        planes = [ObservationPlane.axial("cup_exit", self.top_m, radius_m=self.wehnelt_aperture_m)]
        if (d := self.anode) is not None:
            planes.append(ObservationPlane.axial("anode_exit", self.top_m + d.gap_m + d.thickness_m,
                                                 radius_m=d.aperture_m))
        return tuple(planes)

    def wiring(self, instance):
        return Wiring.direct(instance, ("wehnelt", "anode") if self.anode else ("wehnelt",))

    @property
    def electrodes(self):
        bottom, ceiling, top = -self.skirt_m, self.ceiling_m, self.top_m
        c, r, a = self.chamfer_m, self.wehnelt_radius_m, self.wehnelt_aperture_m
        if 2*c >= min(self.front_wall_m, r-a, top-bottom) or c >= min(self.cavity_radius_m-a, r-self.cavity_radius_m):
            raise ValueError("Chamfer exceeds available section")
        cup = Revolve(Path.polygon(
            (self.cavity_radius_m, bottom), (r-c, bottom), (r, bottom+c), (r, top-c),
            (r-c, top), (a+c, top), (a, top-c), (a, ceiling+c),
            (a+c, ceiling), (self.cavity_radius_m, ceiling)))
        electrodes = (Electrode(Body("wehnelt", cup), "wehnelt"),)
        if (d := self.anode) is None:
            return electrodes
        start = top + d.gap_m
        end, r, a = start + d.thickness_m, d.radius_m, d.aperture_m
        if 2*c >= min(d.thickness_m, r-a):
            raise ValueError("Chamfer exceeds anode section")
        anode = Revolve(Path.polygon(
            (a+c, start), (r-c, start), (r, start+c), (r, end-c),
            (r-c, end), (a+c, end), (a, end-c), (a, start+c)))
        return electrodes + (Electrode(Body("anode", anode), "anode"),)
