"""Local transverse gun. The two annular profiles include the designed chamfers."""
from dataclasses import dataclass, fields

import numpy as np

from ...fields.wiring import Wiring
from ...geometry.curves import Helix, Path
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.solids import Revolve, Sweep
from ...physics.quantities import integer, real64


@dataclass(frozen=True)
class GunGeometry:
    coil_radius_m: float = 0.0003
    wire_radius_m: float = 0.00005
    turns: int = 5
    pitch_m: float = 0.0002
    center_z_m: float = 0.0009
    skirt_m: float = 0.0005
    cavity_reference_m: float = 0.001
    cavity_gap_m: float = 0.0005
    front_wall_m: float = 0.0005
    cavity_radius_m: float = 0.0015
    wehnelt_radius_m: float = 0.004
    wehnelt_aperture_m: float = 0.001
    anode_gap_m: float = 0.012
    anode_radius_m: float = 0.008
    anode_aperture_m: float = 0.0015
    anode_thickness_m: float = 0.001
    chamfer_m: float = 0.0001

    def __post_init__(self):
        for dimension in fields(self):
            convert = integer if dimension.name == "turns" else real64
            value = convert(getattr(self, dimension.name))
            if value <= 0:
                raise ValueError("Geometry dimensions must be finite and positive.")
            object.__setattr__(self, dimension.name, value)
        if self.launch_clearance_m <= 0:
            raise ValueError("The filament must clear adjacent turns and the Wehnelt cavity.")
        if not (self.wehnelt_aperture_m < self.cavity_radius_m < self.wehnelt_radius_m
                and self.anode_aperture_m < self.anode_radius_m):
            raise ValueError("Electrode radii are inconsistent.")

    @property
    def launch_clearance_m(self):
        """Limit on a normal launch offset from axial pitch and the cavity envelope."""
        ceiling = self.axial_faces_m[1] - self.center_z_m - self.coil_radius_m
        side = self.cavity_radius_m - np.hypot(self.pitch_m*self.turns/2, self.coil_radius_m)
        return min(self.pitch_m/2, ceiling, side) - self.wire_radius_m

    @property
    def axial_faces_m(self):
        ceiling = self.cavity_reference_m + self.cavity_gap_m
        top = ceiling + self.front_wall_m
        anode = top + self.anode_gap_m
        return -self.skirt_m, ceiling, top, anode, anode + self.anode_thickness_m

    @property
    def filament_placement(self):
        sign = (-1)**self.turns
        return Placement(((0, 0, 1), (sign, 0, 0), (0, sign, 0)),
                         (-self.pitch_m*self.turns/2, 0., self.center_z_m))

    def filament_path(self, handedness=1):
        return Helix(self.coil_radius_m, self.pitch_m, self.turns, handedness)

    def filament_center_m(self, turns_from_start, *, handedness=1):
        return self.filament_placement.position(self.filament_path(handedness).position_m(turns_from_start))

    @property
    def frames(self):
        return {"anode_exit": Placement(translation_m=(0., 0., self.axial_faces_m[-1])),
                "filament": self.filament_placement}

    def wiring(self, instance):
        return Wiring.direct(instance, ("filament", "wehnelt", "anode"))

    @property
    def electrodes(self):
        bottom, ceiling, top, start, end = self.axial_faces_m
        c, r, a = self.chamfer_m, self.wehnelt_radius_m, self.wehnelt_aperture_m
        if 2*c >= min(self.front_wall_m, self.anode_thickness_m, self.anode_radius_m-self.anode_aperture_m,
                      r-a, top-bottom) or c >= min(self.cavity_radius_m-a, r-self.cavity_radius_m):
            raise ValueError("Chamfer exceeds available section")
        cup = Revolve(Path.polygon(
            (self.cavity_radius_m, bottom), (r-c, bottom), (r, bottom+c), (r, top-c),
            (r-c, top), (a+c, top), (a, top-c), (a, ceiling+c),
            (a+c, ceiling), (self.cavity_radius_m, ceiling)))
        r, a = self.anode_radius_m, self.anode_aperture_m
        anode = Revolve(Path.polygon(
            (a+c, start), (r-c, start), (r, start+c), (r, end-c),
            (r-c, end), (a+c, end), (a, end-c), (a, start+c)))
        filament = Sweep(Path((self.filament_path(),)), self.wire_radius_m)
        bodies = (Body("filament", filament, self.filament_placement), Body("wehnelt", cup), Body("anode", anode))
        return tuple(Electrode(body, body.name) for body in bodies)
