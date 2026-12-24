"""Finite electrodes and separate, ideal nonrelativistic sector optics."""

from dataclasses import dataclass, replace
from math import log1p, sqrt
from typing import Literal, get_args

from ...fields.accuracy import Refinement, Resolution
from ...fields.query import RestrictedField
from ...fields.radial import RadialField
from ...fields.wiring import Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.extent import Extent
from ...geometry.placement import Placement
from ...geometry.sector import SectorWindow
from ...physics.quantities import integer, real64


SectorShape = Literal["cylinder", "sphere"]


@dataclass(frozen=True)
class ElectricSector:
    geometric_inputs_only = True
    suggested_metrics = (
        ("bending", ("radial_field", "orbit_error", "dispersion")),
    )

    def path_section(self, fraction):
        return self.window.path_section(fraction)

    window: SectorWindow
    thickness_m: float
    shape: SectorShape

    def __post_init__(self):
        t = real64(self.thickness_m)
        w = self.window
        if not 0 < t < w.inner_m or self.shape not in get_args(SectorShape):
            raise ValueError("Specify an admissible wall thickness and cylinder or sphere")
        if self.shape == "sphere" and w.height_m >= 2*(w.inner_m-t):
            raise ValueError("Spherical electrodes must stay clear of both poles")
        object.__setattr__(self, "thickness_m", t)

    @property
    def electrodes(self):
        w, t = self.window, self.thickness_m
        bands = (("inner", w.inner_m-t, w.inner_m), ("outer", w.outer_m, w.outer_m+t))
        return tuple(Electrode(Body(key, replace(w, inner_m=a, outer_m=b).solid(
            spherical=self.shape == "sphere")), key) for key, a, b in bands)

    def wiring(self, instance):
        return Wiring.direct(instance, ("inner", "outer"))

    @property
    def frames(self):
        return self.window.frames

    @property
    def planes(self):
        w = self.window
        # A spherical inner wall curves toward the axis away from the equator.
        if self.shape == "sphere":
            w = replace(w, inner_m=sqrt(w.inner_m**2-(w.height_m/2)**2))
        return w.planes

    def refinements(self, *, divisions, fringe_m):
        n, f = integer(divisions), real64(fringe_m)
        if n < 1 or f < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        w = self.window
        a, h = w.outer_m+self.thickness_m+f, w.height_m/2+f
        scale = min(self.thickness_m, w.outer_m-w.inner_m, w.height_m, w.inner_m*abs(w.sweep_rad))/n
        return (Refinement(("local", "gap"), Extent((-a, -a, -h), (a, a, h)), Resolution.isotropic(scale)),)

    def voltages_v(self, species, *, radius_m, kinetic_j, orbit_v):
        """Both potentials for a tangential circular orbit, including the common reference."""
        r, energy, phi = map(real64, (radius_m, kinetic_j, orbit_v))
        self.window.orbit(r)
        if energy <= 0 or not species.charge_c:
            raise ValueError("Specify a positive orbit energy and signed charge")

        def potential(distance):
            drop = (distance-r)/distance if self.shape == "sphere" else log1p((distance-r)/r)
            return phi+2*energy/species.charge_c*drop
        return {"inner": potential(self.window.inner_m), "outer": potential(self.window.outer_m)}

    def ideal_field(self, *, inner_v, outer_v, instance, placement=Placement()):
        w = self.window
        axis = None if self.shape == "sphere" else placement.rotation[:, 2]
        field = RadialField(w.inner_m, w.outer_m, inner_v, outer_v, placement.translation_m, axis, instance)
        return RestrictedField(field, w.cuts(placement, instance))

    def optics(self, *, radius_m):
        from ...analysis.optics.rays import sector_optics
        self.window.orbit(radius_m)
        n = 1 if self.shape == "sphere" else 2
        return sector_optics(radius_m=radius_m, angle_rad=abs(self.window.sweep_rad),
                             radial_index=n, vertical_index=2-n, variable="total_energy_over_kinetic")
