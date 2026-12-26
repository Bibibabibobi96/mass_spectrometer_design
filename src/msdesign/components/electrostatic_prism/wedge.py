"""Isosceles 90-degree electrostatic prism with its apex at y=z=0."""
from dataclasses import dataclass, field
from math import asin, cos, pi, sin, sqrt

import numpy as np

from ...fields.wiring import Connection, Wiring
from ...geometry.curves import Path
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.electrodes import facing_plates
from ...geometry.shapes import ObservationPlane
from ...physics.interfaces import potential_step
from ...physics.quantities import real64, real_fields, vector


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
    shield_gap_m: float = field(default=.001, metadata={"hint": "Normal clearance from each triangle edge."})
    frame_width_m: float = field(default=.002, metadata={"hint": "Minimum Y rim. Z follows unless specified."})
    shield_thickness_m: float = field(default=.003, metadata={"hint": "Thickness of each shield plate along X."})
    start_bridge_m: float = field(default=0., metadata={"hint": "Bridge width at minimum Y. Zero leaves this end open."})
    end_bridge_m: float = field(default=0., metadata={"hint": "Bridge width at maximum Y. Zero leaves this end open."})
    frame_z_width_m: float | None = field(default=None, metadata={"hint": "Independent rim at both Z edges."})

    def __post_init__(self):
        real_fields(self, "height_m", "gap_m", "plate_thickness_m", "shield_gap_m", "frame_width_m",
                    "shield_thickness_m", "start_bridge_m", "end_bridge_m")
        if min(self.height_m, self.gap_m, self.plate_thickness_m, self.shield_gap_m,
               self.frame_width_m, self.shield_thickness_m) <= 0 or (
                self.frame_z_width_m is not None and real64(self.frame_z_width_m) <= 0):
            raise ValueError("Specify positive prism and shield dimensions")
        lower_rim = self.frame_width_m + (sqrt(2.)-1)*self.shield_gap_m
        if not (0 <= self.start_bridge_m <= lower_rim and 0 <= self.end_bridge_m <= self.frame_width_m):
            raise ValueError("Each prism bridge must fit within its end of the frame")

    @property
    def electrodes(self):
        h, c, w = self.height_m, self.shield_gap_m, self.frame_width_m
        triangle = Path.polygon((0., 0.), (-h, h), (-h, -h))
        plates = facing_plates(triangle, gap_m=self.gap_m, thickness_m=self.plate_thickness_m, group="bias")
        # Offset the two slopes by c normal to the edge. Keep the rectangle centered on the original triangle.
        tip = sqrt(2.)*c
        corner = h+c+tip
        aperture = Path.polygon((tip, 0.), (-h-c, corner), (-h-c, -corner))
        lo, hi, z = -h-tip-w, tip+w, corner+(self.frame_z_width_m or w)
        frame = Path.polygon((lo, -z), (hi, -z), (hi, z), (lo, z))
        shield = facing_plates(frame, gap_m=self.gap_m, thickness_m=self.shield_thickness_m,
                               group="grounded_shield", name="shield", aperture=aperture,
                               start_bridge_m=self.start_bridge_m, end_bridge_m=self.end_bridge_m)
        return plates + shield

    @property
    def planes(self):
        h, n = self.height_m, 1/sqrt(2.)
        return tuple(ObservationPlane(name, (0., -h/2, sign*h/2), normal=(0., sign*n, n),
                                      half_widths_m=(self.gap_m/2, h*n), width_axis=(1., 0., 0.))
                     for sign, name in ((-1, "negative_z"), (1, "positive_z")))

    def wiring(self, instance):
        bias = instance, "bias"
        return Wiring({bias: Connection(0., {bias: 1.}), (instance, "grounded_shield"): Connection(0., {})})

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
