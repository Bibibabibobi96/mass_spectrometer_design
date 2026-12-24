"""Local +z is forward, positive differential voltage means lower minus upper."""

from dataclasses import dataclass
from math import atan, hypot, pi, sqrt, tan
from typing import NamedTuple

import numpy as np

from ...fields.accuracy import Refinement, Resolution
from ...fields.electric import UniformField
from ...fields.query import RestrictedField
from ...fields.samples import FieldSample, FieldStatus
from ...fields.wiring import Wiring
from ...geometry.electrodes import Body, Electrode
from ...geometry.extent import Extent
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane, box_faces
from ...geometry.solids import Box
from ...physics.quantities import integer, real64


class Deflection(NamedTuple):
    angle_rad: float | None
    exit_y_m: float | None
    target_y_m: float | None
    contact_z_m: float | None


def _factor(species, axial_energy_j):
    energy = real64(axial_energy_j)
    if energy <= 0 or not species.charge_c:
        raise ValueError("Specify a charged particle and positive axial energy")
    return species.charge_c/(2*energy)


def length_for_angle_m(species, *, axial_energy_j, field_v_m, angle_rad):
    angle = real64(angle_rad)
    strength = real64(field_v_m)*_factor(species, axial_energy_j)
    if not abs(angle) < pi/2 or not strength or tan(angle)/strength <= 0:
        raise ValueError("No unique positive length on the forward branch")
    return tan(angle)/strength


def length_for_shift_m(species, *, axial_energy_j, field_v_m, target_y_m, drift_m):
    """Positive kinematic length at fixed field. Check the physical gap separately."""
    shift, drift = real64(target_y_m), real64(drift_m)
    strength = real64(field_v_m)*_factor(species, axial_energy_j)
    if drift < 0 or not strength or shift/strength <= 0:
        raise ValueError("No unique positive length at the specified downstream shift")
    # Rationalize the positive root to retain small deflections at long drifts.
    square = 2*shift/strength
    return square/(drift+hypot(drift, sqrt(square)))


def gap_for_angle_m(species, *, axial_energy_j, difference_v, length_m, angle_rad):
    length, angle, dv = map(real64, (length_m, angle_rad, difference_v))
    if length <= 0 or not 0 < abs(angle) < pi/2:
        raise ValueError("Require positive length and nonzero forward angle")
    gap = _factor(species, axial_energy_j)*dv*length/tan(angle)
    if gap <= abs(tan(angle))*length:
        raise ValueError("No unobstructed positive gap for this polarity and angle")
    return gap


@dataclass(frozen=True)
class ParallelPlates:
    geometric_inputs_only = True
    suggested_metrics = (
        ("steering", ("transverse_impulse", "uniformity", "fringe")),
    )

    @property
    def measurement_sites(self):
        return {"center": Section(Placement(translation_m=(0., 0., self.length_m/2)))}

    gap_m: float
    width_m: float
    length_m: float
    thickness_m: float

    def __post_init__(self):
        for name in ("gap_m", "width_m", "length_m", "thickness_m"):
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError("Positive plate dimensions required")
            object.__setattr__(self, name, value)

    @property
    def electrodes(self):
        shape = Box(self.width_m, self.thickness_m, self.length_m)
        offset = (self.gap_m+self.thickness_m)/2
        return tuple(Electrode(Body(name, shape, Placement(translation_m=(0., y, 0.))), name)
                     for name, y in (("lower", -offset), ("upper", offset)))

    def wiring(self, instance):
        return Wiring.direct(instance, ("lower", "upper"))

    @property
    def planes(self):
        return tuple(ObservationPlane.axial(key, z, half_widths_m=(self.width_m/2, self.gap_m/2))
                     for key, z in (("entrance", 0.), ("exit", self.length_m)))

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in self.planes}

    def refinements(self, *, divisions, fringe_m):
        n, fringe = integer(divisions), real64(fringe_m)
        if n < 1 or fringe < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        x, y = self.width_m/2, self.gap_m/2+self.thickness_m
        size = min(self.width_m, self.length_m, self.gap_m, self.thickness_m)/n
        extent = Extent((-x, -y, -fringe), (x, y, self.length_m+fringe))
        return (Refinement(("local", "plates"), extent, Resolution.isotropic(size)),)

    def ideal_field(self, *, lower_v, upper_v, instance, placement=Placement()):
        ey = (real64(lower_v)-real64(upper_v))/self.gap_m
        field = UniformField(FieldSample(FieldStatus.VALID, placement.vector((0., ey, 0.))))
        axes = ((-self.width_m/2, self.width_m/2), (-self.gap_m/2, self.gap_m/2), (0., self.length_m))
        return RestrictedField(field, tuple(box_faces(axes, placement, instance)))

    def voltage_v(self, species, *, axial_energy_j, angle_rad=None, target_y_m=None, drift_m=0.):
        """Centered axial input. Return lower minus upper. Reject intercepted designs."""
        drift = real64(drift_m)
        if (angle_rad is None) == (target_y_m is None) or drift < 0:
            raise ValueError("Specify either angle or displacement and nonnegative drift")
        if angle_rad is not None:
            angle = real64(angle_rad)
            if abs(angle) >= pi/2:
                raise ValueError("Require forward exit")
            slope = tan(angle)
        else:
            slope = real64(target_y_m)/(self.length_m/2+drift)
        if abs(slope)*self.length_m >= self.gap_m:
            raise ValueError("Target intercepts a plate")
        return slope*self.gap_m/(_factor(species, axial_energy_j)*self.length_m)

    def deflect(self, species, *, axial_energy_j, difference_v, drift_m=0.):
        """Centered axial input. A hit makes all downstream predictions unavailable."""
        drift = real64(drift_m)
        if drift < 0:
            raise ValueError("Negative drift")
        slope = _factor(species, axial_energy_j)*real64(difference_v)*self.length_m/self.gap_m
        if abs(slope)*self.length_m >= self.gap_m:
            return Deflection(None, None, None, np.sqrt(self.gap_m*self.length_m/abs(slope)))
        return Deflection(atan(slope), slope*self.length_m/2, slope*(self.length_m/2+drift), None)
