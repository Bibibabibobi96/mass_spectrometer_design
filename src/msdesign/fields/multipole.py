"""Regular cylindrical and self-similar conical electrostatic harmonics."""

from dataclasses import dataclass, field
from functools import cached_property
from math import hypot
from typing import get_args

import numpy as np

from ..geometry.placement import Placement
from ..geometry.shapes import ObservationPlane, cylinder_faces
from ..physics.quantities import circle_direction, integer, real64
from .drive import Drive, breaks_s
from .query import Region, sample_regions
from .samples import FieldSample, FieldStatus


@dataclass(frozen=True)
class Harmonic:
    """One regular spatial mode. The angle rotates its positive lobe, not the clock."""

    order: int
    drive: Drive
    angle_rad: float = 0.

    def __post_init__(self):
        object.__setattr__(self, "order", integer(self.order))
        object.__setattr__(self, "angle_rad", real64(self.angle_rad))
        if self.order < 1 or type(self.drive) not in get_args(Drive):
            raise ValueError("Specify a positive order and a waveform")

    @cached_property
    def phase(self):
        return complex(*circle_direction(-self.order*self.angle_rad))


@dataclass(frozen=True)
class MultipoleField:
    """Modes share an aperture and axis. No end fields or material."""

    order: int
    radius_m: float
    z_min_m: float
    z_max_m: float
    drive: Drive
    instance: str = "multipole"
    placement: Placement = field(default_factory=Placement)
    angle_rad: float = 0.
    additional: tuple[Harmonic, ...] = ()
    exit_radius_m: float | None = None

    def __post_init__(self):
        first = Harmonic(self.order, self.drive, self.angle_rad)
        object.__setattr__(self, "order", first.order)
        object.__setattr__(self, "angle_rad", first.angle_rad)
        object.__setattr__(self, "additional", tuple(self.additional))
        if any(type(mode) is not Harmonic for mode in self.additional):
            raise TypeError("Additional modes require Harmonic")
        for name in ("radius_m", "z_min_m", "z_max_m"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if self.exit_radius_m is not None:
            object.__setattr__(self, "exit_radius_m", real64(self.exit_radius_m))
            if self.exit_radius_m <= 0:
                raise ValueError("Positive exit radius required")
        if self.radius_m <= 0 or self.z_min_m >= self.z_max_m:
            raise ValueError("Specify positive multipole order, aperture and increasing axial extent")
        if type(self.instance) is not str or not self.instance.strip() or type(self.placement) is not Placement:
            raise ValueError("Specify field instance name and pose")

    @cached_property
    def modes(self):
        return (Harmonic(self.order, self.drive, self.angle_rad), *self.additional)

    @cached_property
    def breaks_s(self):
        return breaks_s(m.drive for m in self.modes)

    @cached_property
    def faces(self):
        base = ObservationPlane.axial("radius", self.z_min_m, radius_m=self.radius_m)
        base = base.placed(self.placement, instance=self.instance)
        return cylinder_faces(base, self.z_max_m-self.z_min_m, top_radius_m=self.exit_radius_m)

    @cached_property
    def slope(self):
        return ((self.exit_radius_m or self.radius_m)-self.radius_m)/(self.z_max_m-self.z_min_m)

    def harmonic_scale(self, x, y, z):
        """Local inverse length and minus its logarithmic gradient in the axial frame."""
        k = self.slope
        if not k:
            return 1/self.radius_m, (0., 0., 0.)
        radius = self.radius_m+k*(z-self.z_min_m)
        d = hypot(radius, k*x, k*y) if np.ndim(x) == 0 else np.hypot(radius, np.hypot(k*x, k*y))
        h = k*k/(d*(d+radius))
        return (1+hypot(1., k))/(d+radius), (x*h, y*h, k/d)

    @cached_property
    def regions(self):
        return (Region(self.faces, self._analytic, open_faces=self.faces[2:], batch=self._batch),)

    def _require_domain(self, position_m):
        if not self.regions[0].covers(position_m):
            raise ValueError("Outside ideal multipole aperture or axial range")

    def potential_v(self, position_m, time_s):
        self._require_domain(position_m)
        return self._evaluate(position_m, real64(time_s), potential=True)

    def _evaluate(self, positions, time, *, potential=False):
        x, y, z = self.placement.local_position(positions).T
        scale, (gx, gy, gz) = self.harmonic_scale(x, y, z)
        xy = complex(x, y) if np.ndim(x) == 0 else x+1j*y
        w = xy*scale
        if potential:
            return sum(m.drive.voltage_v(time)*(m.phase*w**m.order).real for m in self.modes)
        derivative = sum(m.phase*m.order*w**(m.order-1) *
                         (1. if time is None else m.drive.voltage_v(time))
                         for m in self.modes)*scale
        dilation = (derivative*xy).real
        components = (-derivative.real+dilation*gx, derivative.imag+dilation*gy, dilation*gz)
        return self.placement.vector(components if np.ndim(x) == 0 else np.stack(components, axis=-1))

    def _batch(self, positions, times, quantity):
        if quantity != "magnetic_t":
            time = times[0] if np.all(times == times[0]) else times
            return self._evaluate(positions, time, potential=quantity == "potential_v"), "valid"

    def unit_electric_per_m(self, position_m):
        self._require_domain(position_m)
        if self.additional:
            raise ValueError("A single unit response requires one spatial mode")
        return self._evaluate(position_m, None)

    def electric_v_m(self, position_m, time_s):
        self._require_domain(position_m)
        return self._evaluate(position_m, real64(time_s))

    def _analytic(self, position_m, time_s):
        # Only the integrator may extend the selected branch to locate its first exit.
        return FieldSample(FieldStatus.VALID, self._evaluate(position_m, time_s))

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)
