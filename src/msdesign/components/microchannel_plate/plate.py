"""One installed plate. The input is at z=0. Depth increases towards -z."""

from dataclasses import dataclass, field, replace
from math import atan2, cos, pi, sin, sqrt, tan

import numpy as np

from ...fields.wiring import Wiring
from ...geometry.electrodes import AxialPotential, Body, Electrode
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...geometry.solids import Boolean, Box, Cylinder, half_widths
from ...physics.quantities import real64, real_fields, vector


@dataclass(frozen=True)
class Channels:
    diameter_m: float
    pitch_m: float
    tilt_rad: float
    azimuth_rad: float
    open_fraction: float | None = None

    def __post_init__(self):
        real_fields(self, "diameter_m", "pitch_m", "tilt_rad", "azimuth_rad")
        if self.open_fraction is not None:
            real_fields(self, "open_fraction")
        if (not 0 < self.diameter_m < self.pitch_m or not 0 <= self.tilt_rad < pi/2
                or self.open_fraction is not None and not 0 < self.open_fraction <= 1):
            raise ValueError("Specify resolved pore dimensions, tilt and measured open fraction")

    @property
    def direction(self):
        a, t = self.azimuth_rad, self.tilt_rad
        return (cos(a)*sin(t), sin(a)*sin(t), -cos(t))

    @property
    def triangular_area_ratio(self):
        """Ideal round mouths on an equilateral lattice, independent of measured transmission."""
        return pi/(2*sqrt(3))*(self.diameter_m/self.pitch_m)**2

    def path_m(self, thickness_m):
        if real64(thickness_m) <= 0:
            raise ValueError("Require positive plate thickness")
        return thickness_m/cos(self.tilt_rad), thickness_m*tan(self.tilt_rad)

    def angle_rad(self, velocity_m_s, *, placement):
        """Incident velocity against the pore direction, preserving the tilt azimuth."""
        v = placement.local_vector(vector(velocity_m_s, 3))
        if v[2] >= 0:
            raise ValueError("Require an incoming velocity at the input face")
        return atan2(np.linalg.norm(np.cross(v, self.direction)), v @ self.direction)


@dataclass(frozen=True)
class MicrochannelPlate:
    """Concentric disk, annulus or rectangle. Coating widths denote bare outer margins."""
    plate: Cylinder | Box
    active: ObservationPlane = field(metadata={
        "sweep": lambda p, path: path[0] in (("radius_m", "inner_radius_m") if isinstance(p.plate, Cylinder)
                                              else ("half_widths_m",))})
    input_margin_m: float
    output_margin_m: float
    channels: Channels | None = None
    hole_radius_m: float = field(default=0., metadata={"sweep": lambda p, _: isinstance(p.plate, Cylinder)})
    boundary: AxialPotential | None = None
    basis: str | None = None

    def __post_init__(self):
        a = self.active
        if (type(self.plate) not in (Cylinder, Box) or type(a) is not ObservationPlane
                or a.center_m != (0., 0., 0.) or a.normal != (0., 0., 1.)
                or self.channels is not None and type(self.channels) is not Channels):
            raise ValueError("Specify an input area in the local plate frame")
        if a.name == "output":
            raise ValueError("The input area cannot replace the output datum")
        if self.boundary is None:
            if self.basis is not None:
                raise ValueError("Specify the boundary described by the basis")
        elif (type(self.boundary) is not AxialPotential or (self.boundary.front, self.boundary.back)
                != ("input", "output") or not self.basis or not self.basis.strip()):
            raise ValueError("Declare input and output, rim and bore closure and physical basis")
        real_fields(self, "hole_radius_m", "input_margin_m", "output_margin_m")
        r = self.hole_radius_m
        x, y = half_widths(self.plate)
        margins = self.input_margin_m, self.output_margin_m
        if not 0 <= r < min(x, y)-max(margins) or min(margins) < 0:
            raise ValueError("Coatings must fit around any physical hole")
        if isinstance(self.plate, Cylinder):
            if a.radius_m is None or a.inner_radius_m < r or a.radius_m > x:
                raise ValueError("Sensitive annulus must lie on the physical face")
        elif (r or a.half_widths_m is None or a.width_axis != (1., 0., 0.)
              or a.half_widths_m[0] > x or a.half_widths_m[1] > y):
            raise ValueError("Require an aligned sensitive rectangle on an unperforated panel")

    @property
    def frames(self):
        return {"input": Placement(), "output": Placement(translation_m=(0., 0., -self.plate.length_m))}

    @property
    def planes(self):
        return (self.active,)

    @property
    def required_bores(self):
        return ("plate",) if self.hole_radius_m else ()

    @property
    def coatings(self):
        x, y = half_widths(self.plate)
        def face(name, margin, sign):
            kwargs = (dict(radius_m=x-margin, inner_radius_m=self.hole_radius_m)
                      if isinstance(self.plate, Cylinder)
                      else dict(half_widths_m=(x-margin, y-margin), width_axis=(1., 0., 0.)))
            return ObservationPlane(name, self.frames[name].translation_m, normal=(0., 0., sign), **kwargs)
        return face("input", self.input_margin_m, 1.), face("output", self.output_margin_m, -1.)

    @property
    def bodies(self):
        shape = self.plate
        if self.hole_radius_m:
            shape = Boolean("difference", shape, (Cylinder(self.hole_radius_m, shape.length_m),))
        return (Body("plate", shape, self.frames["output"]),)

    @property
    def electrodes(self):
        if self.boundary is None:
            raise ValueError("Use the effective plane alone or explicitly prescribe the full exterior")
        return (Electrode(self.bodies[0], self.boundary),)

    def wiring(self, instance):
        return Wiring.direct(instance, ("input", "output"))

    def bias_v(self, drives, *, instance, time_s):
        potentials = drives.voltages_v(time_s)
        return potentials[instance, "output"] - potentials[instance, "input"]

    def pore_axis(self, center_xy_m, *, placement):
        """Endpoints of one straight channel. No claim about avalanche or lattice occupancy."""
        if self.channels is None:
            raise ValueError("Unknown pore geometry")
        start = np.array((*vector(center_xy_m, 2), 0.))
        length, _ = self.channels.path_m(self.plate.length_m)
        if not self.active.in_aperture(start):
            raise ValueError("Pore center outside declared area")
        end = start + length*np.array(self.channels.direction)
        xy, step = start[:2], end[:2]-start[:2]
        u = np.clip(-xy @ step / (step @ step), 0., 1.) if step.any() else 0.
        outside = (np.linalg.norm(end[:2]) > self.plate.radius_m if isinstance(self.plate, Cylinder)
                   else np.any(abs(end[:2]) > half_widths(self.plate)))
        if outside or np.linalg.norm(xy+u*step) < self.hole_radius_m:
            raise ValueError("Pore axis leaves the physical plate")
        return placement.position([start, end])

    def project_geometry(self, project):
        return replace(self, boundary=None, basis=None)
