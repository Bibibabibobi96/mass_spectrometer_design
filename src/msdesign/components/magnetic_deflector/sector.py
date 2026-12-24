"""Ideal normal-entry sector. Magnetic poles and coil engineering are outside this model."""

from dataclasses import dataclass

import numpy as np

from ...fields.electric import UniformField
from ...fields.query import RestrictedField
from ...fields.samples import FieldSample, FieldStatus
from ...geometry.placement import Placement
from ...geometry.sector import SectorWindow
from ...physics.kinematics import magnetic_rigidity_tm
from ...physics.quantities import real64


@dataclass(frozen=True)
class MagneticSector:
    geometric_inputs_only = True
    suggested_metrics = (
        ("bending", ("normal_flux", "orbit_error", "dispersion")),
    )

    def path_section(self, fraction):
        return self.window.path_section(fraction)

    window: SectorWindow
    electrodes = ()

    def wiring(self, instance):
        """No electric potential inputs in this model."""
        return ()

    @property
    def frames(self):
        return self.window.frames

    @property
    def planes(self):
        return self.window.planes

    def magnetic_t(self, species, *, radius_m, kinetic_j):
        """Signed local Bz, including charge and orbit orientation."""
        r, energy = real64(radius_m), real64(kinetic_j)
        self.window.orbit(r)
        if energy <= 0:
            raise ValueError("Specify positive in-plane kinetic energy")
        sign = -np.sign(species.charge_c)*np.sign(self.window.sweep_rad)
        return sign*magnetic_rigidity_tm(species, energy)/r

    def radius_m(self, species, *, magnetic_t, kinetic_j):
        b, energy = real64(magnetic_t), real64(kinetic_j)
        if energy <= 0 or species.charge_c*b*self.window.sweep_rad >= 0:
            raise ValueError("No positive-energy orbit with the requested bend direction")
        r = magnetic_rigidity_tm(species, energy)/abs(b)
        self.window.orbit(r)
        return r

    def ideal_field(self, *, magnetic_t, instance, placement=Placement()):
        bz = real64(magnetic_t)
        field = UniformField(FieldSample(FieldStatus.VALID, magnetic_t=placement.vector((0., 0., bz))))
        faces = self.window.cylinders(placement, instance) + self.window.cuts(placement, instance)
        return RestrictedField(field, faces)

    def optics(self, *, radius_m):
        from ...analysis.optics.rays import sector_optics
        self.window.orbit(radius_m)
        return sector_optics(radius_m=radius_m, angle_rad=abs(self.window.sweep_rad),
                             radial_index=1, vertical_index=0, variable="momentum_fraction")
