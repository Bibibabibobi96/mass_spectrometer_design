"""Isosceles 90-degree electrostatic prism with its apex at y=z=0."""
from dataclasses import dataclass
from math import asin, cos, pi, sin, sqrt

import numpy as np

from ...fields.wiring import Wiring
from ...geometry.curves import Path
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.electrodes import facing_plates
from ...geometry.shapes import ObservationPlane
from ...physics.interfaces import potential_step
from ...physics.quantities import real64, vector


@dataclass(frozen=True)
class PrismTransit:
    entry_m: tuple[float, float, float]
    exit_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    approach_s: float
    transit_s: float


@dataclass(frozen=True)
class RightAnglePrism:
    geometric_inputs_only = True
    suggested_metrics = (
        ("injection", ("incidence_angle", "potential_step", "exit_direction")),
    )

    @property
    def measurement_sites(self):
        return {"mid_gap": Section(Placement(translation_m=(0., -self.height_m/2, 0.)))}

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

    @property
    def frames(self):
        return {p.name: p.placement for p in self.planes}

    def transit(self, position_m, velocity_m_s, *, species, bias_v):
        """Static hard boundaries, starting upstream in the prism's local frame."""
        p, v = np.array(vector(position_m, 3)), np.array(vector(velocity_m_s, 3))
        bias = real64(bias_v)
        if not species.charge_c:
            raise ValueError("Require a charged projectile")
        entry, exit_face = self.planes

        def cross(point, speed, face):
            normal_speed = speed @ face.normal
            if normal_speed <= 0:
                raise ValueError("Ray does not enter the forward branch")
            dt = -face.signed_distance_m(point)/normal_speed
            hit = point + speed*dt
            if (dt < 0 or not -self.height_m < hit[1] < 0
                    or abs(hit[0]) >= self.gap_m/2 or not face.in_aperture(hit)):
                raise ValueError("Ray misses the open prism face or touches its edge")
            return hit, float(dt)

        start, approach = cross(p, v, entry)
        inner = potential_step(v, entry.normal, species.charge_to_mass_c_kg, bias)
        end, duration = cross(start, inner, exit_face)
        outgoing = potential_step(inner, exit_face.normal, species.charge_to_mass_c_kg, -bias)
        return PrismTransit(vector(start, 3), vector(end, 3), vector(outgoing, 3), approach, duration)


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
