"""Local +z is forward, positive differential voltage means lower minus upper."""

from dataclasses import dataclass, field
from functools import cached_property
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
class PlateChange:
    """Adjust about the inner face at its upstream edge, in guide axes."""
    name: str
    width_m: float | None = None
    length_m: float | None = None
    thickness_m: float | None = None
    adjustment: Placement = Placement()

    def __post_init__(self):
        if self.name not in ("upper", "lower") or not isinstance(self.adjustment, Placement):
            raise ValueError("Specify upper or lower and a rigid plate adjustment")
        for k in ("width_m", "length_m", "thickness_m"):
            if getattr(self, k) is not None:
                object.__setattr__(self, k, real64(getattr(self, k)))
                if getattr(self, k) <= 0:
                    raise ValueError("Positive local plate dimensions required")


@dataclass(frozen=True)
class ParallelPlates:
    geometric_inputs_only = True
    suggested_metrics = (
        ("steering", ("transverse_impulse", "uniformity", "fringe")),
    )

    @property
    def measurement_sites(self):
        return {"center": Section(Placement(translation_m=(0., 0., self._length_m/2)))}

    gap_m: float
    width_m: float
    length_m: float
    thickness_m: float
    editable_electrodes = ("lower", "upper")
    changes: tuple[PlateChange, ...] = field(default=(), metadata={
        "electrode_changes": True, "axis_names": lambda rows: (r.name for r in rows)})

    def inactive_inputs(self):
        return {k for k in ("width_m", "length_m", "thickness_m")
                if sum(getattr(c, k) is not None for c in self.changes) == 2}

    def __post_init__(self):
        object.__setattr__(self, "changes", tuple(self.changes))
        if len({c.name for c in self.changes}) != len(self.changes):
            raise ValueError("Use one change per plate")
        for name in ("gap_m", "width_m", "length_m", "thickness_m"):
            value = real64(getattr(self, name))
            if value <= 0:
                raise ValueError("Positive plate dimensions required")
            object.__setattr__(self, name, value)
        if self.changes and all(np.array_equal(c.adjustment.rotation, np.eye(3)) for c in self.changes):
            (a, b), (c, d) = (e.body.bounds_m for e in self.electrodes)
            if np.all(np.maximum(a, c) <= np.minimum(b, d)):
                raise ValueError("Plates overlap or touch")

    @cached_property
    def electrodes(self):
        result = []
        edits = {c.name: c for c in self.changes}
        for name, sign in (("lower", -1), ("upper", 1)):
            c = edits.get(name) or PlateChange(name)
            shape = Box(c.width_m or self.width_m, c.thickness_m or self.thickness_m, c.length_m or self.length_m)
            face = Placement(translation_m=(0., sign*self.gap_m/2, 0.)).compose(c.adjustment)
            pose = face.compose(Placement(translation_m=(0., sign*shape.depth_m/2, 0.)))
            result.append(Electrode(Body(name, shape, pose), name))
        return tuple(result)

    @property
    def _length_m(self):
        return max(e.body.shape.length_m for e in self.electrodes)

    def _ideal(self):
        a, b = (e.body.shape for e in self.electrodes)
        if a.length_m != b.length_m or a.width_m != b.width_m or any(
                c.adjustment != Placement() for c in self.changes):
            raise ValueError("Use the installed field for unequal faces or adjusted plates")
        return a

    def wiring(self, instance):
        return Wiring.direct(instance, ("lower", "upper"))

    @property
    def planes(self):
        width = min(e.body.shape.width_m for e in self.electrodes)
        return tuple(ObservationPlane.axial(key, z, half_widths_m=(width/2, self.gap_m/2))
                     for key, z in (("entrance", 0.), ("exit", self._length_m)))

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in self.planes}

    def refinements(self, *, divisions, fringe_m):
        n, fringe = integer(divisions), real64(fringe_m)
        if n < 1 or fringe < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        bodies = [e.body for e in self.electrodes]
        low, high = np.stack([b.bounds_m for b in bodies], axis=1)
        gap = low[1, 1]-high[0, 1]
        if gap <= 0:
            raise ValueError("Measure clearance for overlapping plate envelopes before refining")
        size = min(gap, *(min(b.shape.width_m, b.shape.length_m, b.shape.depth_m) for b in bodies))/n
        pad = (0., 0., fringe)
        extent = Extent(low.min(axis=0)-pad, high.max(axis=0)+pad)
        return (Refinement(("local", "plates"), extent, Resolution.isotropic(size)),)

    def ideal_field(self, *, lower_v, upper_v, instance, placement=Placement()):
        shape = self._ideal()
        ey = (real64(lower_v)-real64(upper_v))/self.gap_m
        field = UniformField(FieldSample(FieldStatus.VALID, placement.vector((0., ey, 0.))))
        axes = ((-shape.width_m/2, shape.width_m/2), (-self.gap_m/2, self.gap_m/2), (0., shape.length_m))
        return RestrictedField(field, tuple(box_faces(axes, placement, instance)))

    def voltage_v(self, species, *, axial_energy_j, angle_rad=None, target_y_m=None, drift_m=0.):
        """Centered axial input. Return lower minus upper. Reject intercepted designs."""
        shape = self._ideal()
        drift = real64(drift_m)
        if (angle_rad is None) == (target_y_m is None) or drift < 0:
            raise ValueError("Specify either angle or displacement and nonnegative drift")
        if angle_rad is not None:
            angle = real64(angle_rad)
            if abs(angle) >= pi/2:
                raise ValueError("Require forward exit")
            slope = tan(angle)
        else:
            slope = real64(target_y_m)/(shape.length_m/2+drift)
        if abs(slope)*shape.length_m >= self.gap_m:
            raise ValueError("Target intercepts a plate")
        return slope*self.gap_m/(_factor(species, axial_energy_j)*shape.length_m)

    def deflect(self, species, *, axial_energy_j, difference_v, drift_m=0.):
        """Centered axial input. A hit makes all downstream predictions unavailable."""
        shape = self._ideal()
        drift = real64(drift_m)
        if drift < 0:
            raise ValueError("Negative drift")
        slope = _factor(species, axial_energy_j)*real64(difference_v)*shape.length_m/self.gap_m
        if abs(slope)*shape.length_m >= self.gap_m:
            return Deflection(None, None, None, np.sqrt(self.gap_m*shape.length_m/abs(slope)))
        return Deflection(atan(slope), slope*shape.length_m/2, slope*(shape.length_m/2+drift), None)
