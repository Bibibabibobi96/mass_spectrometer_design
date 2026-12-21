"""Isosceles 90-degree electrostatic prism with its apex at y=z=0."""
from dataclasses import dataclass
from math import asin, cos, pi, sin, sqrt

from ...fields.wiring import Wiring
from ...geometry.curves import Path
from ...geometry.electrodes import facing_plates
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import real64


@dataclass(frozen=True)
class RightAnglePrism:
    height_m: float
    gap_m: float
    plate_thickness_m: float

    def __post_init__(self):
        for name in ("height_m", "gap_m", "plate_thickness_m"):
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError("Specify positive prism dimensions")
            object.__setattr__(self, name, value)

    @property
    def electrodes(self):
        h = self.height_m
        triangle = Path.polygon((0., 0.), (-h, h), (-h, -h))
        return facing_plates(triangle, gap_m=self.gap_m, thickness_m=self.plate_thickness_m, group="bias")

    @property
    def planes(self):
        h, n = self.height_m, 1/sqrt(2.)
        return tuple(ObservationPlane(name, (0., -h/2, sign*h/2), normal=(0., sign*n, n),
                                      half_widths_m=(self.gap_m/2, h*n), width_axis=(1., 0., 0.))
                     for sign, name in ((-1, "negative_z"), (1, "positive_z")))

    def wiring(self, instance):
        return Wiring.direct(instance, ("bias",))


def _angle(value):
    angle = real64(value)
    if abs(angle) >= pi/4:
        raise ValueError("Require forward crossing of both wedge faces")
    return angle


def _energy(value):
    energy = real64(value)
    if energy <= 0:
        raise ValueError("Specify positive in-plane kinetic energy per unit absolute charge")
    return energy


def required_barrier_v(energy_v, entry_rad, exit_rad):
    """Effective barrier sign(q)*delta_phi, angles measured from +z toward +y."""
    a, b = _angle(entry_rad), _angle(exit_rad)
    return _energy(energy_v) * cos(a+b) * sin(b-a)


def exit_angle_rad(energy_v, entry_rad, barrier_v):
    sine = sin(2*_angle(entry_rad)) + 2*real64(barrier_v)/_energy(energy_v)
    if abs(sine) >= 1:
        raise ValueError("No transmitted branch through both faces")
    return asin(sine)/2
