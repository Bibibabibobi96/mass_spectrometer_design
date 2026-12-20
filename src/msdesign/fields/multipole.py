"""Ideal 2n-pole harmonic on a cylindrical region in its axial frame."""

from dataclasses import dataclass, field
from functools import cached_property
from typing import get_args

from ..geometry.placement import Placement
from ..geometry.shapes import ObservationPlane, cylinder_faces
from ..physics.quantities import integer, real64
from .drive import Drive
from .query import FieldSample, FieldStatus, Region, sample_regions


@dataclass(frozen=True)
class MultipoleField:
    """Potential V(t) Re[((x + iy)/r0)^n]. No end effects or material model."""

    order: int
    radius_m: float
    z_min_m: float
    z_max_m: float
    drive: Drive
    instance: str = "multipole"
    placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        object.__setattr__(self, "order", integer(self.order))
        for name in ("radius_m", "z_min_m", "z_max_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.order < 1 or self.radius_m <= 0 or self.z_min_m >= self.z_max_m:
            raise ValueError("Specify positive multipole order, aperture and increasing axial extent")
        if type(self.drive) not in get_args(Drive):
            raise ValueError("Specify a single multipole mode waveform")
        if type(self.instance) is not str or not self.instance.strip() or type(self.placement) is not Placement:
            raise ValueError("Specify field instance name and pose")

    @property
    def breaks_s(self):
        return self.drive.breaks_s

    @cached_property
    def faces(self):
        base = ObservationPlane.axial("radius", self.z_min_m, radius_m=self.radius_m)
        base = base.placed(self.placement, instance=self.instance)
        return cylinder_faces(base, self.z_max_m-self.z_min_m)

    @cached_property
    def regions(self):
        return (Region(self.faces, self._analytic, open_faces=self.faces[2:]),)

    def _require_domain(self, position_m):
        if not self.regions[0].covers(position_m):
            raise ValueError("Outside ideal multipole aperture or axial range")

    def potential_v(self, position_m, time_s):
        self._require_domain(position_m)
        x, y, _ = self.placement.local_position(position_m)
        return self.drive.voltage_v(real64(time_s)) * ((complex(x, y)/self.radius_m)**self.order).real

    def _unit_gradient(self, position_m):
        x, y, _ = self.placement.local_position(position_m)
        derivative = self.order/self.radius_m * (complex(x, y)/self.radius_m)**(self.order-1)
        return self.placement.vector((derivative.real, -derivative.imag, 0.))

    def unit_electric_per_m(self, position_m):
        self._require_domain(position_m)
        return -self._unit_gradient(position_m)

    def electric_v_m(self, position_m, time_s):
        return self.drive.voltage_v(real64(time_s))*self.unit_electric_per_m(position_m)

    def _analytic(self, position_m, time_s):
        # Only the integrator may extend the selected branch to locate its first exit.
        return FieldSample(FieldStatus.VALID, -self.drive.voltage_v(time_s)*self._unit_gradient(position_m))

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)
