"""Rectilinear two-section trap. Local injection +x, extraction +y, SI."""

from dataclasses import dataclass, field, fields
from functools import cached_property
from math import sqrt

from ...geometry.curves import BSplineCurve, Line, Path
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Cylinder, Extrude, Moved, Solid, bored, require_solid
from ...physics.quantities import real64, vector
from .electrodes import extraction_wiring

_INJECTION = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
_EXTRACTION = ((1, 0, 0), (0, 0, 1), (0, -1, 0))


@dataclass(frozen=True)
class ElectrodeChange:
    """A local adjustment, with either a blade edge displacement or a complete replacement solid."""
    name: str
    edge_sag_m: float = 0.
    adjustment: Placement = Placement()
    shape: Solid | None = None

    def __post_init__(self):
        if type(self.name) is not str or not self.name or type(self.adjustment) is not Placement:
            raise ValueError("Select a named IP electrode and a rigid adjustment")
        object.__setattr__(self, "edge_sag_m", real64(self.edge_sag_m))
        if self.shape is not None:
            require_solid(self.shape)
            if self.edge_sag_m:
                raise ValueError("A complete replacement defines its own surface")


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
                for name, x in (("hp_start", 0.), ("pressure_split", self.split_m),
                                ("trap_axis", self.extraction_x_m))}

    high_m: float
    low_m: float
    aperture_m: float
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
    changes: tuple[ElectrodeChange, ...] = field(default=(), metadata={
        "electrode_changes": True, "axis_names": lambda rows: (row.name for row in rows)})

    def __post_init__(self):
        for f in fields(self):
            if f.name == "changes":
                continue
            value = getattr(self, f.name)
            if f.name in ("corner_radii_m", "outer_radii_m", "pull_slit_m", "shield_slit_m", "outer_span_m"):
                value = vector(value, 2)
                if min(value) <= 0:
                    raise ValueError("Positive dimensions required")
            else:
                value = real64(value)
                if value <= 0:
                    raise ValueError("Positive dimensions required")
            object.__setattr__(self, f.name, value)
        r, w, t, g = self.aperture_m, self.blade_half_width_m, self.wall_m, self.gap_m
        if not (min(self.high_m, self.low_m) > 2*g
                and max(self.entrance_radius_m, self.end_half_width_m) < self.lens_half_width_m):
            raise ValueError("Check free lengths and apertures")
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

        changes = tuple(self.changes)
        if any(type(c) is not ElectrodeChange for c in changes) or len({c.name for c in changes}) != len(changes):
            raise ValueError("Specify at most one change per IP electrode")
        object.__setattr__(self, "changes", changes)
        if changes:
            _ = self.electrodes  # Reject unresolved edits even before a field or export is requested.

    @property
    def split_m(self):
        return self.high_m

    @property
    def extraction_x_m(self):
        return self.split_m+self.low_m/2

    @property
    def frames(self):
        poses = {e.body.name: e.body.placement for e in self.electrodes}
        shell = poses["low_shield"]
        # The slit datum follows the shield. Moving a plate does not move the nominal trap axis.
        exit_point = (self.shield_radius_m+self.wall_m, 0., self.low_m/2-self.gap_m)
        slit = Placement(((0, 0, 1), (0, -1, 0), (1, 0, 0)), exit_point)
        return {"entrance": poses["entrance"],
                "trap": Placement(_EXTRACTION, (self.extraction_x_m, 0., 0.)),
                "extraction": shell.compose(slit)}

    @cached_property
    def electrodes(self):
        return tuple(_electrodes(self))

    def wiring(self, instance):
        """Standard in-phase installation. Other RF phase settings require their own wiring."""
        return extraction_wiring(instance)


def two_pressure_design():
    """Illustrative 100/80 mm model with explicit assumed blade and lens dimensions."""
    return Rectilinear(high_m=.1, low_m=.08, aperture_m=.002,
                       gap_m=.0005, wall_m=.0005, blade_half_width_m=.001,
                       split_half_gap_m=.0004, corner_radii_m=(.002, .0035), corner_width_m=.0004,
                       outer_radii_m=(.002, .00185), auxiliary_thickness_m=.0002,
                       inner_radius_m=.0014, inner_length_m=.0025, lens_half_width_m=.003,
                       entrance_radius_m=.001, end_half_width_m=.0022, shield_radius_m=.003,
                       pull_slit_m=(.008, .0008), shield_slit_m=(.008, .0008), outer_span_m=(.038, .038))


def _blade(stock, sag, slit):
    """Quadratic section in transverse width and outward depth, extruded along local x."""
    x, a, t = stock.width_m, stock.depth_m/2, stock.length_m
    if not sag:
        return stock if slit is None else bored(stock, Box(*slit, t))

    def face(depth):
        # One midpoint knot keeps the control hull inside the actual depth range.
        return BSplineCurve(degree=2, knots=(0, 0, 0, .5, 1, 1, 1),
                            control_points_m=((-a, depth+sag), (-a/2, depth), (a/2, depth), (a, depth+sag)))

    section = Path((face(0.), Line((a, sag), (a, t+sag)), face(t).reversed(),
                    Line((-a, t+sag), (-a, sag))))
    body = Moved(Extrude(section, x), Placement(_INJECTION, (-x/2, 0., 0.)))
    if slit is None:
        return body
    # Cut through both displaced surfaces. The specified opening is the projected x/y rectangle.
    cut = Moved(Box(*slit, 3*t+abs(sag)), Placement(translation_m=(0., 0., min(sag, 0.)-t)))
    return Boolean("difference", body, (cut,))


def _electrodes(d):
    t, r, w, g = d.wall_m, d.aperture_m, d.blade_half_width_m, d.gap_m
    split, end, center = d.split_m, d.split_m+d.low_m, d.extraction_x_m
    xl, xh = split+g, end-g
    changes = {c.name: c for c in d.changes}

    def part(group, name, solid, pose, *, blade=False, slit=None):
        edit = changes.pop(name, None)
        if edit:
            delta = edit.adjustment
            pose = Placement(delta.rotation @ pose.rotation, pose.translation_m+delta.translation_m)
        if edit and edit.shape is not None:
            solid = edit.shape
        elif blade:
            sag = edit.edge_sag_m if edit else 0.
            radius = d.inner_radius_m-solid.length_m/2 if group == 11 else r
            if not -radius < sag < d.shield_radius_m-radius-solid.length_m:
                raise ValueError("Blade surface reaches the axis or shield")
            solid = _blade(solid, sag, slit)
        elif edit and edit.edge_sag_m:
            raise ValueError(f"Specify a complete shape for {name}, edge sag requires a blade")
        return Electrode(Body(name, solid, pose), f"E{group:02d}")

    for sign, tag in ((1, "plus"), (-1, "minus")):
        # In each blade frame +z points away from the axis, with x along the beam.
        across_y = ((1, 0, 0), (0, 0, sign), (0, -sign, 0))
        across_z = ((1, 0, 0), (0, sign, 0), (0, 0, sign))
        stock = Box(d.high_m-2*g, 2*w, t)
        yield part(3, "high_y_"+tag, stock, Placement(across_y, (split/2, sign*r, 0)), blade=True)
        yield part(4, "high_z_"+tag, stock, Placement(across_z, (split/2, 0, sign*r)), blade=True)
        for j, side in enumerate((1, -1)):
            u = d.split_half_gap_m
            yield part(7+j, f"side_{tag}_{j}", Box(xh-xl, w-u, t),
                       Placement(across_z, (center, side*(u+w)/2, sign*r)), blade=True)
            a, b, h = *d.corner_radii_m, d.corner_width_m
            sheet = Extrude(Path.polygon((g, a), (split-g, b), (split-g, b+h), (g, a+h)), h)
            ny, nz = sign/sqrt(2), side/sqrt(2)
            pose = Placement(((1, 0, 0), (0, ny, -nz), (0, nz, ny)), (0, nz*h/2, -ny*h/2))
            yield part(9, f"corner_{tag}_{j}", sheet, pose)
        h = d.auxiliary_thickness_m
        a, b = d.outer_radii_m
        left, right = d.outer_span_m
        edge = [(center-left, b), (center, a), (center+right, b)]
        sheet = Extrude(Path.polygon(*edge, *((x, z+h) for x, z in reversed(edge))), h)
        pose = Placement(((1, 0, 0), (0, 0, -sign), (0, sign, 0)), (0, sign*h/2, 0))
        yield part(10, "outer_"+tag, sheet, pose)
        yield part(11, "inner_"+tag, Box(d.inner_length_m, h, h),
                   Placement(across_z, (center, 0, sign*(d.inner_radius_m-h/2))), blade=True)
    stock = Box(xh-xl, 2*w, t)
    yield part(5, "pull", stock, Placement(_EXTRACTION, (center, r, 0)), blade=True, slit=d.pull_slit_m)
    push_axes = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
    yield part(6, "push", stock, Placement(push_axes, (center, -r, 0)), blade=True)
    lens = Box(2*d.lens_half_width_m, 2*d.lens_half_width_m, t)
    yield part(12, "entrance", bored(lens, Cylinder(d.entrance_radius_m, t)),
               Placement(_INJECTION, (-t, 0, 0)))
    yield part(13, "end", bored(lens, Box(2*d.end_half_width_m, 2*d.end_half_width_m, t)),
               Placement(_INJECTION, (end, 0, 0)))
    a = d.shield_radius_m
    for group, name, x0, length in ((14, "low", xl, xh-xl), (15, "high", g, d.high_m-2*g)):
        shell = bored(Box(2*(a+t), 2*(a+t), length), Box(2*a, 2*a, length))
        if group == 14:
            length_x, width_z = d.shield_slit_m
            cut = Moved(Box(2*t, width_z, length_x), Placement(translation_m=(a+t/2, 0, (length-length_x)/2)))
            shell = Boolean("difference", shell.base, (*shell.tools, cut))
        yield part(group, name+"_shield", shell, Placement(_INJECTION, (x0, 0, 0)))
    if changes:
        raise ValueError(f"Unknown IP electrode: {', '.join(changes)}")
