"""Rectilinear two-section trap. Local injection +x, extraction +y, SI."""

from dataclasses import dataclass, fields
from math import pi, sin, sqrt

from ...geometry.curves import Line, Path
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Cylinder, Extrude, Moved, bored
from ...physics.quantities import integer, paired_direction, real64, vector
from .electrodes import extraction_wiring

_INJECTION = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
_EXTRACTION = ((1, 0, 0), (0, 0, 1), (0, -1, 0))


@dataclass(frozen=True, kw_only=True)
class Rectilinear:
    geometric_inputs_only = True
    planes = ()
    suggested_metrics = (
        ("capture", ("rf_center", "trapping_depth", "cooling")),
        ("extraction", ("residual_rf", "extraction_impulse", "transmission")),
    )

    @property
    def measurement_sites(self):
        return {name: Section(Placement(_INJECTION, (x, 0., 0.)), self.aperture_m)
                for name, x in (("guide_end", self.guide_m), ("pressure_split", self.split_m),
                                ("trap_axis", self.extraction_x_m))}

    guide_m: float
    high_m: float
    low_m: float
    aperture_m: float
    guide_order: int
    rod_radius_m: float
    gap_m: float
    wall_m: float
    blade_half_width_m: float
    split_half_gap_m: float
    corner_radii_m: tuple[float, float]
    corner_width_m: float
    outer_radii_m: tuple[float, float]
    auxiliary_thickness_m: float
    inner_radius_m: float
    inner_length_m: float
    lens_half_width_m: float
    entrance_radius_m: float
    end_half_width_m: float
    shield_radius_m: float
    pull_slit_m: tuple[float, float]
    shield_slit_m: tuple[float, float]
    outer_span_m: tuple[float, float]

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("corner_radii_m", "outer_radii_m", "pull_slit_m", "shield_slit_m", "outer_span_m"):
                value = vector(value, 2)
                if min(value) <= 0:
                    raise ValueError("Positive dimensions required")
            else:
                value = integer(value) if f.name == "guide_order" else real64(value)
                if value <= 0:
                    raise ValueError("Positive dimensions required")
            object.__setattr__(self, f.name, value)
        r, w, t, g = self.aperture_m, self.blade_half_width_m, self.wall_m, self.gap_m
        if not (self.guide_order >= 2 and self.guide_m > t+g and min(self.high_m, self.low_m) > 2*g
                and self.rod_radius_m < (r+self.rod_radius_m)*sin(pi/(2*self.guide_order))
                and max(self.entrance_radius_m, self.end_half_width_m) < self.lens_half_width_m):
            raise ValueError("Check guide clearance, free lengths and apertures")
        h = self.auxiliary_thickness_m
        if not (h/2 < self.split_half_gap_m < w < r
                and (min(self.corner_radii_m)-self.corner_width_m/2)/sqrt(2) > w
                and max(r+t, max(self.outer_radii_m)+h,
                        (max(self.corner_radii_m)+1.5*self.corner_width_m)/sqrt(2)) < self.shield_radius_m
                and self.inner_radius_m+h < min(self.outer_radii_m)
                and max(self.outer_span_m) < self.low_m/2-g
                and self.inner_length_m < self.low_m-2*g):
            raise ValueError("Check RF, auxiliary and shield clearances")
        for (length, width), half in ((self.pull_slit_m, w), (self.shield_slit_m, self.shield_radius_m)):
            if length >= self.low_m-2*g or width >= 2*half:
                raise ValueError("Slit exceeds its electrode")

    @property
    def split_m(self):
        return self.guide_m+self.high_m

    @property
    def extraction_x_m(self):
        return self.split_m+self.low_m/2

    @property
    def frames(self):
        return {"entrance": Placement(_INJECTION),
                "trap": Placement(_EXTRACTION, (self.extraction_x_m, 0., 0.)),
                "extraction": Placement(_EXTRACTION, (self.extraction_x_m, self.shield_radius_m+self.wall_m, 0.))}

    @property
    def electrodes(self):
        return tuple(_electrodes(self))

    def wiring(self, instance):
        """Standard in-phase installation. Other RF phase settings require their own wiring."""
        return extraction_wiring(instance)


def two_pressure_design():
    """Illustrative 30/100/80 mm model with explicit assumed blade and lens dimensions."""
    return Rectilinear(guide_m=.03, high_m=.1, low_m=.08, aperture_m=.002, guide_order=4,
                       rod_radius_m=.0006, gap_m=.0005, wall_m=.0005, blade_half_width_m=.001,
                       split_half_gap_m=.0004, corner_radii_m=(.002, .0035), corner_width_m=.0004,
                       outer_radii_m=(.002, .00185), auxiliary_thickness_m=.0002,
                       inner_radius_m=.0014, inner_length_m=.0025, lens_half_width_m=.003,
                       entrance_radius_m=.001, end_half_width_m=.0022, shield_radius_m=.003,
                       pull_slit_m=(.008, .0008), shield_slit_m=(.008, .0008), outer_span_m=(.038, .038))


def _sheet(points, thickness):
    return Extrude(Path(tuple(Line(a, b) for a, b in zip(points, points[1:]+points[:1]))), thickness)


def _electrodes(d):
    t, r, w, g = d.wall_m, d.aperture_m, d.blade_half_width_m, d.gap_m
    start, split, end, center = d.guide_m, d.split_m, d.split_m+d.low_m, d.extraction_x_m
    xl, xh = split+g, end-g
    along_x, along_y = _INJECTION, _EXTRACTION

    def part(group, name, solid, pose):
        return Electrode(Body(name, solid, pose), f"E{group:02d}")

    for i in range(2*d.guide_order):
        y, z = paired_direction(d.guide_order, i, 0.)
        a = r+d.rod_radius_m
        yield part(1+i%2, f"guide_{i}", Cylinder(d.rod_radius_m, start-t-g), Placement(along_x, (0, a*y, a*z)))
    for sign, tag in ((1, "plus"), (-1, "minus")):
        x = (start+split)/2
        y = sign*(r+t/2)
        yield part(3, "high_y_"+tag, Box(d.high_m-2*g, t, 2*w), Placement(translation_m=(x, y, -w)))
        yield part(4, "high_z_"+tag, Box(d.high_m-2*g, 2*w, t), Placement(translation_m=(x, 0, y-t/2)))
        for j, s in enumerate((1, -1)):
            u = d.split_half_gap_m
            yield part(7+j, f"side_{tag}_{j}", Box(xh-xl, w-u, t),
                       Placement(translation_m=(center, s*(u+w)/2, y-t/2)))
            # True tapered planar blade, radial axis along a diagonal of the RF cross section.
            a, b, h = *d.corner_radii_m, d.corner_width_m
            sheet = _sheet([(start+g, a), (split-g, b), (split-g, b+h), (start+g, a+h)], h)
            ny, nz = sign/sqrt(2), s/sqrt(2)
            pose = Placement(((1, 0, 0), (0, ny, -nz), (0, nz, ny)), (0, nz*h/2, -ny*h/2))
            yield part(9, f"corner_{tag}_{j}", sheet, pose)
        h = d.auxiliary_thickness_m
        a, b = d.outer_radii_m
        left, right = d.outer_span_m
        edge = [(center-left, b), (center, a), (center+right, b)]
        sheet = _sheet(edge+[(x, z+h) for x, z in reversed(edge)], h)
        pose = Placement(((1, 0, 0), (0, 0, -sign), (0, sign, 0)), (0, sign*h/2, 0))
        yield part(10, "outer_"+tag, sheet, pose)
        yield part(11, "inner_"+tag, Box(d.inner_length_m, h, h),
                   Placement(translation_m=(center, 0, sign*d.inner_radius_m-h/2)))
    yield part(5, "pull", bored(Box(xh-xl, 2*w, t), Box(*d.pull_slit_m, t)), Placement(along_y, (center, r, 0)))
    yield part(6, "push", Box(xh-xl, t, 2*w), Placement(translation_m=(center, -r-t/2, -w)))
    lens = Box(2*d.lens_half_width_m, 2*d.lens_half_width_m, t)
    yield part(12, "entrance", Boolean("difference", lens, (Cylinder(d.entrance_radius_m, t),)),
               Placement(along_x, (start-t, 0, 0)))
    yield part(13, "end", bored(lens, Box(2*d.end_half_width_m, 2*d.end_half_width_m, t)),
               Placement(along_x, (end, 0, 0)))
    a = d.shield_radius_m
    for group, name, x0, length in ((14, "low", xl, xh-xl), (15, "high", start+g, d.high_m-2*g)):
        shell = bored(Box(2*(a+t), 2*(a+t), length), Box(2*a, 2*a, length))
        if group == 14:
            length_x, width_z = d.shield_slit_m
            cut = Moved(Box(2*t, width_z, length_x), Placement(translation_m=(a+t/2, 0, (length-length_x)/2)))
            shell = Boolean("difference", shell.base, (*shell.tools, cut))
        yield part(group, name+"_shield", shell, Placement(along_x, (x0, 0, 0)))
