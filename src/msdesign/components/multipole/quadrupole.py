"""Circular rods and independent ideal hyperbolic quadrupole response."""

from dataclasses import dataclass, replace

import numpy as np

from ...fields.drive import Ramp, Drive, RFDrive, StaticDrive
from ...fields.wiring import Connection, Wiring
from ...fields.multipole import MultipoleField
from ...fields.accuracy import Refinement, Resolution
from ...geometry.extent import Extent
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.solids import Cylinder
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import integer, real64


@dataclass(frozen=True)
class CircularQuadrupole:
    """Finite rods grouped along x and y."""

    inscribed_radius_m: float
    rod_radius_m: float
    rod_z_min_m: float
    rod_z_max_m: float

    def __post_init__(self):
        for name in ("inscribed_radius_m", "rod_radius_m", "rod_z_min_m", "rod_z_max_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if min(self.inscribed_radius_m, self.rod_radius_m) <= 0 or self.rod_z_min_m >= self.rod_z_max_m:
            raise ValueError("Quadrupole requires positive finite radii and nonempty axial range")
        if np.sqrt(2) * (self.inscribed_radius_m + self.rod_radius_m) <= 2 * self.rod_radius_m:
            raise ValueError("Adjacent rods intersect")

    @property
    def rod_centers_xy_m(self):
        offset = self.inscribed_radius_m + self.rod_radius_m
        return ((offset, 0.0), (-offset, 0.0), (0.0, offset), (0.0, -offset))

    def with_aperture(self, radius_m, *, keep):
        """Change the aperture at fixed rod radius or fixed rod/aperture ratio."""
        radius_m = real64(radius_m)
        if keep not in ("rod_radius", "ratio"):
            raise ValueError("Specify fixed rod radius or radius ratio")
        rod = self.rod_radius_m
        if keep == "ratio":
            rod *= radius_m / self.inscribed_radius_m
        return replace(self, inscribed_radius_m=radius_m, rod_radius_m=rod)

    @property
    def electrodes(self):
        names = ("x_plus", "x_minus", "y_plus", "y_minus")
        rod = Cylinder(self.rod_radius_m, self.rod_z_max_m - self.rod_z_min_m)
        return tuple(Electrode(Body(name, rod, Placement(translation_m=(*xy, self.rod_z_min_m))), group)
                     for name, group, xy in zip(names, ("x", "x", "y", "y"), self.rod_centers_xy_m, strict=True))

    def balanced_mode(self, instance):
        """One volt of the differential mode means +1 V on x and −1 V on y."""
        return {(instance, "x"): 1, (instance, "y"): -1}

    def refinements(self, *, divisions, fringe_m):
        """Resolve the bore, rod curvature and nearest inter-rod gap at the installed dimensions."""
        n, fringe = integer(divisions), real64(fringe_m)
        if n <= 0 or fringe < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        r, a = self.inscribed_radius_m, self.rod_radius_m
        h = min(r, a, np.sqrt(2)*(r+a)-2*a)/n
        half = r+2*a
        region = Extent((-half, -half, self.rod_z_min_m-fringe), (half, half, self.rod_z_max_m+fringe))
        return (Refinement(("local", "rods"), region, Resolution.isotropic(h)),)

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in self.planes}

    def wiring(self, instance):
        """Two independent differential controls relative to the local reference."""
        return Wiring({key: Connection(0., {(instance, "rf"): sign, (instance, "dc"): sign})
                       for key, sign in self.balanced_mode(instance).items()})

    def balanced_response(self, instance):
        """One spatial variation, retaining independent RF and differential DC controls."""
        mode = (instance, "balanced")
        rows = {k: Connection(0., {mode: sign}) for k, sign in self.balanced_mode(instance).items()}
        return Wiring(rows), Wiring({mode: Connection(0., {(instance, "rf"): 1., (instance, "dc"): 1.})})

    def group_drives(self, instance, rf, *, common_v=None, differential_v=0.):
        if type(rf) is not RFDrive:
            raise ValueError("Explicit RF drive required")
        dc = differential_v if type(differential_v) is Ramp else StaticDrive(differential_v)
        fixed = self.wiring(instance)
        drives = {(instance, "rf"): rf, (instance, "dc"): dc}
        if common_v is not None:
            common = instance, "common"
            fixed = fixed.referenced_to(common)
            drives[common] = StaticDrive(common_v)
        return fixed.bind(drives)

    def ratio_scan(self, instance, rf, *, dc_per_peak, common_v=None):
        """One ramp sets the RF envelope and the signed differential DC during flight."""
        if type(rf) is not RFDrive or type(rf.amplitude_v) is not Ramp or rf.stop_s is not None:
            raise ValueError("Ratio scan requires untruncated RF amplitude ramp")
        a, k = rf.amplitude_v, real64(dc_per_peak)
        dc = Ramp(a.start_s, a.stop_s, k*a.start_v, k*a.stop_v, a.shape)
        return self.group_drives(instance, rf, common_v=common_v, differential_v=dc)

    @property
    def planes(self):
        return (ObservationPlane.axial("entrance", self.rod_z_min_m, radius_m=self.inscribed_radius_m),
                ObservationPlane.axial("exit", self.rod_z_max_m, radius_m=self.inscribed_radius_m))


@dataclass(frozen=True)
class IdealQuadrupole:
    """Axially invariant hyperbolic model within a circular aperture."""

    inscribed_radius_m: float
    z_min_m: float
    z_max_m: float

    def __post_init__(self):
        for name in ("inscribed_radius_m", "z_min_m", "z_max_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.inscribed_radius_m <= 0 or self.z_min_m >= self.z_max_m:
            raise ValueError("Ideal quadrupole requires positive finite aperture and nonempty axial range")

    def driven_by(self, drive: Drive, *, instance="multipole", placement=Placement()):
        return MultipoleField(2, self.inscribed_radius_m, self.z_min_m, self.z_max_m, drive, instance, placement)
