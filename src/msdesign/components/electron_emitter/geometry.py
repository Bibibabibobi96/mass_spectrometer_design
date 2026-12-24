"""Active patches on cathodes. Wires emit on the lateral surface, disks on +z."""
from dataclasses import dataclass, replace
from math import hypot, pi, tau

import numpy as np

from ...fields.wiring import Wiring
from ...geometry.curves import Helix, Path
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.solids import Cylinder, Sweep
from ...physics.quantities import integer, real64


class _Cathode:
    suggested_metrics = (
        ("emission", ("normal_field", "potential_barrier", "emission_current")),
    )

    def surface_section(self, u, phi):
        """Surface coordinates are the same as for physical emission. Local +Z points into vacuum."""
        if not 0 <= real64(u) <= 1:
            raise ValueError("Surface fraction outside the emitter")
        p, n, tangent = self.surface(np.array([u]), np.array([real64(phi)]))
        x = tangent[0]/np.linalg.norm(tangent[0])
        return Section(Placement(np.column_stack((x, np.cross(n[0], x), n[0])), p[0]))

    @property
    def measurement_sites(self):
        return {"emission": self.surface_section(.5, 0.)}

    planes = ()

    @property
    def electrodes(self):
        return (Electrode(self.body, self.body.name),)

    def envelope_m(self, placement):
        return self.body.placed(placement).bounds_m

    def wiring(self, instance):
        return Wiring.direct(instance, (self.body.name,))

    def _dimensions(self, *names):
        if self.material is not None and (not isinstance(self.material, str) or not self.material.strip()):
            raise ValueError("Specify emitter material")
        for name in names:
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError("Positive emitter dimensions required")
            object.__setattr__(self, name, value)

    def project_geometry(self, project):
        return replace(self, material=None)


@dataclass(frozen=True)
class HelicalFilament(_Cathode):
    coil_radius_m: float = .0003
    wire_radius_m: float = .00005
    turns: int = 5
    pitch_m: float = .0002
    handedness: int = 1
    material: str | None = "tungsten"

    def __post_init__(self):
        self._dimensions("coil_radius_m", "wire_radius_m", "pitch_m")
        object.__setattr__(self, "turns", integer(self.turns))
        object.__setattr__(self, "handedness", self.path.handedness)
        if self.clearance_m <= 0:
            raise ValueError("Wire radius exceeds curvature or turn clearance")

    def envelope_m(self, placement):
        # A conservative screen for installation, not an adapter's solid measurement.
        ends = placement.position(((0., 0., 0.), (0., 0., self.pitch_m*self.turns)))
        half = self.wire_radius_m + self.coil_radius_m*np.linalg.norm(placement.rotation[:, :2], axis=1)
        return ends.min(axis=0)-half, ends.max(axis=0)+half

    @property
    def path(self):
        return Helix(self.coil_radius_m, self.pitch_m, self.turns, self.handedness)

    @property
    def clearance_m(self):
        # Lower bound from chord >= 4 R |delta turns| within half a turn.
        r = 4*self.coil_radius_m
        spacing = self.pitch_m*r/hypot(r, self.pitch_m)
        return min(spacing/2, 1/self.path.curvature_m_inv) - self.wire_radius_m

    @property
    def body(self):
        return Body("filament", Sweep(Path((self.path,)), self.wire_radius_m))

    @property
    def area_m2(self):
        return tau*self.wire_radius_m*self.turns*hypot(tau*self.coil_radius_m, self.pitch_m)

    def surface(self, u, phi):
        return self.path.tube_surface(u*self.turns, phi, self.wire_radius_m)


@dataclass(frozen=True)
class StraightFilament(_Cathode):
    wire_radius_m: float
    length_m: float
    material: str | None

    def __post_init__(self):
        self._dimensions("wire_radius_m", "length_m")

    @property
    def body(self):
        return Body("filament", Cylinder(self.wire_radius_m, self.length_m))

    @property
    def area_m2(self):
        return tau*self.wire_radius_m*self.length_m

    def surface(self, u, phi):
        normal = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(u)))
        tangent = np.broadcast_to([0., 0., 1.], normal.shape)
        return normal*self.wire_radius_m + tangent*(u*self.length_m)[:, None], normal, tangent


@dataclass(frozen=True)
class PlanarCathode(_Cathode):
    radius_m: float
    thickness_m: float
    material: str | None

    def __post_init__(self):
        self._dimensions("radius_m", "thickness_m")

    @property
    def body(self):
        return Body("cathode", Cylinder(self.radius_m, self.thickness_m),
                    Placement(translation_m=(0., 0., -self.thickness_m)))

    @property
    def area_m2(self):
        return pi*self.radius_m**2

    def surface(self, u, phi):
        radial = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(u)))
        return (radial*(np.sqrt(u)*self.radius_m)[:, None], np.broadcast_to([0., 0., 1.], radial.shape),
                np.broadcast_to([1., 0., 0.], radial.shape))
