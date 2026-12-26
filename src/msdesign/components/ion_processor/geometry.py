"""Two-section trap. Pressure split at x=0, injection along +x, extraction along +y, SI."""

from dataclasses import dataclass, field, fields
from functools import cached_property
from math import sqrt, ulp

from ...geometry.curves import BSplineCurve, Line, Path
from ...geometry.electrodes import Body, Electrode
from ...geometry.measurement import Section
from ...geometry.placement import Placement, YZ_TO_X
from ...geometry.solids import Boolean, Box, Cylinder, Extrude, Moved, Solid, attained_bounds_m, bored, require_solid
from ...physics.quantities import real64, vector
from .electrodes import extraction_wiring

_EXTRACTION = ((1, 0, 0), (0, 0, 1), (0, -1, 0))
_ENCLOSURE = {"entrance", "end", "high_shield", "low_shield"}
_MAIN_BLADES = {"high_y_plus", "high_y_minus", "high_z_plus", "high_z_minus", "pull", "push",
                "side_plus_0", "side_plus_1", "side_minus_0", "side_minus_1"}
_INNER = {"inner_plus", "inner_minus"}


def _is_blade(name):
    return name in _MAIN_BLADES or name in _INNER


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

    def inactive_inputs(self):
        return set() if self.shape is None and _is_blade(self.name) else {"edge_sag_m"}


@dataclass(frozen=True, kw_only=True)
class Rectilinear:
    geometric_inputs_only = True
    planes = ()
    split_m = 0.
    suggested_metrics = (
        ("capture", ("rf_center", "trapping_depth", "cooling")),
        ("extraction", ("residual_rf", "extraction_impulse", "transmission")),
    )

    @property
    def measurement_sites(self):
        return {name: Section(Placement(YZ_TO_X, (x, 0., 0.)), self.aperture_m)
                for name, x in (("hp_start", self.hp_start_m), ("pressure_split", self.split_m),
                                ("trap_axis", self.extraction_x_m))}

    high_m: float = field(metadata={"label": "HP length"})
    low_m: float = field(metadata={"label": "LP length"})
    aperture_m: float = field(metadata={"label": "Bore radius"})
    gap_m: float = field(metadata={"label": "End gap", "hint": "Axial gap at each end plate."})
    split_gap_m: float = field(default=.001, metadata={"hint": "Full axial gap centered at the pressure split."})
    extraction_offset_m: float = field(default=0., metadata={
        "hint": "Signed shift from mid-LP along X. Positive moves the exit toward the closed end."})
    wall_m: float = field(metadata={"label": "Blade thickness"})
    blade_half_width_m: float = field(metadata={"label": "Blade width", "display_factor": 2.})
    split_half_gap_m: float = field(metadata={
        "label": "LP side gap Y", "display_factor": 2., "advanced": True})
    corner_radii_m: tuple[float, float] = field(metadata={"advanced": True, "hint": "HP radii at inlet and split."})
    corner_width_m: float = field(metadata={"advanced": True})
    outer_radii_m: tuple[float, float] = field(metadata={"advanced": True, "hint": "LP radii at bend and ends."})
    auxiliary_thickness_m: float = field(metadata={"advanced": True})
    inner_radius_m: float = field(metadata={"advanced": True})
    inner_length_m: float = field(metadata={"advanced": True})
    entrance_radius_m: float
    shield_half_size_m: tuple[float, float] = field(default=(.003, .003), metadata={
        "axis_names": lambda size: ("y", "z"), "label": "Shield inside", "display_factor": 2.})
    shield_thickness_m: float = .0005
    pull_slit_m: tuple[float, float] = field(metadata={"label": "Pull slit [X, Z]"})
    shield_slit_m: tuple[float, float] = field(metadata={"label": "Shield slit [X, Z]"})
    outer_inset_m: tuple[float, float] = field(default=(.002, .002), metadata={
        "advanced": True, "hint": "Axial setbacks from the pressure split and the closed end."})
    changes: tuple[ElectrodeChange, ...] = field(default=(), metadata={
        "label": "Local changes", "electrode_changes": True, "axis_names": lambda rows: (row.name for row in rows)})

    def inactive_inputs(self):
        """Only stock dimensions lose their effect. Placements and datums survive replacement."""
        replaced = {c.name for c in self.changes if c.shape is not None}
        if not replaced:
            return set()
        inactive = set()
        if "pull" in replaced:
            inactive.add("pull_slit_m")
        if _MAIN_BLADES <= replaced:
            inactive.add("wall_m")
        if _INNER <= replaced:
            inactive.add("inner_length_m")
        if {"outer_plus", "outer_minus"} <= replaced:
            inactive.update(("outer_radii_m", "outer_inset_m"))
        if {"corner_plus_0", "corner_plus_1", "corner_minus_0", "corner_minus_1"} <= replaced:
            inactive.add("corner_radii_m")
        return inactive

    def __post_init__(self):
        changes = tuple(self.changes)
        if any(type(c) is not ElectrodeChange for c in changes) or len({c.name for c in changes}) != len(changes):
            raise ValueError("Specify at most one change per IP electrode")
        if any(c.name in _ENCLOSURE for c in changes):
            raise ValueError("Use the IP enclosure dimensions to preserve the entrance and side exit")
        object.__setattr__(self, "changes", changes)
        for f in fields(self):
            if f.name == "changes":
                continue
            value = getattr(self, f.name)
            if f.name in ("corner_radii_m", "outer_radii_m", "pull_slit_m", "shield_slit_m", "outer_inset_m",
                          "shield_half_size_m"):
                value = vector(value, 2)
                if min(value) <= 0:
                    raise ValueError("Positive dimensions required")
            else:
                value = real64(value)
                if f.name != "extraction_offset_m" and value <= 0:
                    raise ValueError("Positive dimensions required")
            object.__setattr__(self, f.name, value)
        inactive = self.inactive_inputs()
        r, w, t = self.aperture_m, self.blade_half_width_m, self.wall_m
        limit = min(self.shield_half_size_m)
        if min(self.high_m, self.low_m) <= self.gap_m+self.split_gap_m/2 or self.entrance_radius_m >= limit:
            raise ValueError("Check free lengths and the entrance aperture")
        h = self.auxiliary_thickness_m
        if not h/2 < self.split_half_gap_m < w < r < limit or (not changes and r+t >= limit):
            raise ValueError("Check RF, auxiliary and shield clearances")
        if "corner_radii_m" not in inactive and not (
                (min(self.corner_radii_m)-self.corner_width_m/2)/sqrt(2) > w and
                (changes or (max(self.corner_radii_m)+1.5*self.corner_width_m)/sqrt(2) < limit)):
            raise ValueError("Check corner blade clearances")
        lo, hi = self._lp_edges_m
        x = self.extraction_x_m
        # A slit flush with an end is open there. Do not mistake roundoff for a rim.
        room = min(x-lo, hi-x)-4*ulp(self.low_m)
        left, right = self._outer_edges_m
        if "outer_radii_m" not in inactive and not (
                self.inner_radius_m+h < min(self.outer_radii_m) and
                (changes or max(self.outer_radii_m)+h < self.shield_half_size_m[1]) and lo < left < x < right < hi):
            raise ValueError("Check outer electrode clearances")
        if "inner_length_m" not in inactive and self.inner_length_m/2 >= room:
            raise ValueError("Inner electrode exceeds the low-pressure section")
        for key, half in (("pull_slit_m", w), ("shield_slit_m", self.shield_half_size_m[1])):
            length, width = getattr(self, key)
            if key not in inactive and (length/2 >= room or width >= 2*half):
                raise ValueError("Slit exceeds its electrode")

        if changes:
            _ = self.electrodes  # Reject unresolved edits even before a field or export is requested.

    @property
    def hp_start_m(self):
        return -self.high_m

    @property
    def pressure_edges_m(self):
        """Axial limits for a bath that ends at both inner cap faces."""
        return self.hp_start_m, self.split_m, self.low_m

    @property
    def _lp_edges_m(self):
        return self.split_gap_m/2, self.low_m-self.gap_m

    @property
    def _outer_edges_m(self):
        return self.outer_inset_m[0], self.low_m-self.outer_inset_m[1]

    @property
    def extraction_x_m(self):
        return self.low_m/2+self.extraction_offset_m

    @property
    def frames(self):
        outer_y = self.shield_half_size_m[0]+self.shield_thickness_m
        return {"entrance": Placement(YZ_TO_X, (self.hp_start_m-self.shield_thickness_m, 0., 0.)),
                "hp_start": Placement(YZ_TO_X, (self.hp_start_m, 0., 0.)),
                "pressure_split": Placement(YZ_TO_X),
                "end": Placement(YZ_TO_X, (self.low_m, 0., 0.)),
                "trap": Placement(_EXTRACTION, (self.extraction_x_m, 0., 0.)),
                "extraction": Placement(_EXTRACTION, (self.extraction_x_m, outer_y, 0.))}

    @cached_property
    def electrodes(self):
        return tuple(_electrodes(self))

    @property
    def editable_electrodes(self):
        return tuple(e.body.name for e in self.electrodes if e.body.name not in _ENCLOSURE)

    def _stock(self, length):
        y, z = self.shield_half_size_m
        t = self.shield_thickness_m
        return Box(2*(y+t), 2*(z+t), length)

    def _sleeve(self, length):
        y, z = self.shield_half_size_m
        return bored(self._stock(length), Box(2*y, 2*z, length))

    @cached_property
    def mechanical_bodies(self):
        """Insulating collars close the shell between electrically independent conductors."""
        g, split = self.gap_m, self.split_gap_m
        return tuple(Body(name, self._sleeve(length), Placement(YZ_TO_X, (x, 0., 0.)))
                     for name, x, length in (("entrance_insulator", self.hp_start_m, g),
                                             ("split_insulator", -split/2, split),
                                             ("end_insulator", self.low_m-g, g)))

    @cached_property
    def bodies(self):
        return tuple(e.body for e in self.electrodes) + self.mechanical_bodies

    def wiring(self, instance):
        """Standard in-phase installation. Other RF phase settings require their own wiring."""
        return extraction_wiring(instance)


def two_pressure_design():
    """Illustrative 100/80 mm model with a round entrance, closed end and one side exit."""
    return Rectilinear(high_m=.1, low_m=.08, aperture_m=.002,
                       gap_m=.0005, wall_m=.0005, blade_half_width_m=.001,
                       split_half_gap_m=.0004, corner_radii_m=(.002, .0035), corner_width_m=.0004,
                       outer_radii_m=(.002, .00185), auxiliary_thickness_m=.0002,
                       inner_radius_m=.0014, inner_length_m=.0025,
                       entrance_radius_m=.001,
                       pull_slit_m=(.008, .0008), shield_slit_m=(.008, .0008))


def _blade(stock, sag, slit, shift):
    """Quadratic section in transverse width and outward depth, extruded along local x."""
    x, a, t = stock.width_m, stock.depth_m/2, stock.length_m

    def face(depth):
        # One midpoint knot keeps the control hull inside the actual depth range.
        return BSplineCurve(degree=2, knots=(0, 0, 0, .5, 1, 1, 1),
                            control_points_m=((-a, depth+sag), (-a/2, depth), (a/2, depth), (a, depth+sag)))

    body = stock
    if sag:
        section = Path((face(0.), Line((a, sag), (a, t+sag)), face(t).reversed(),
                        Line((-a, t+sag), (-a, sag))))
        body = Moved(Extrude(section, x), Placement(YZ_TO_X, (-x/2, 0., 0.)))
    if slit is None:
        return body
    # Cut through both displaced surfaces. The specified opening is the projected x/y rectangle.
    cut = Moved(Box(*slit, 3*t+abs(sag)), Placement(translation_m=(shift, 0., min(sag, 0.)-t)))
    return Boolean("difference", body, (cut,))


def _inside_shield(d, name, shape, pose):
    """Check attained extrema in the installed frame. A loose hull cannot prove interference."""
    box = attained_bounds_m(shape, pose)
    if box is None:
        return
    lo, hi = box
    y, z = d.shield_half_size_m
    clear = (lo[0]-d.hp_start_m, d.low_m-hi[0], y+lo[1], y-hi[1], z+lo[2], z-hi[2])
    if min(clear) <= 4*ulp(max(d.high_m, d.low_m, y, z)):
        raise ValueError(f"IP electrode {name} must clear the shield and both end plates")


def _electrodes(d):
    t, r, w, g = d.wall_m, d.aperture_m, d.blade_half_width_m, d.gap_m
    start, stop = d.hp_start_m+g, -d.split_gap_m/2
    xl, xh = d._lp_edges_m
    hp, lp = (start+stop)/2, (xl+xh)/2
    center = d.extraction_x_m
    changes = {c.name: c for c in d.changes}

    def part(group, name, solid, pose, *, slit=None):
        edit = changes.pop(name, None)
        if edit:
            delta = edit.adjustment
            pose = Placement(delta.rotation @ pose.rotation, pose.translation_m+delta.translation_m)
        if edit and edit.shape is not None:
            solid = edit.shape
        elif _is_blade(name):
            sag = edit.edge_sag_m if edit else 0.
            radius = d.inner_radius_m-solid.length_m/2 if group == 11 else r
            if radius+min(sag, 0.) <= 0:
                raise ValueError("Blade surface reaches the axis")
            solid = _blade(solid, sag, slit, center-lp)
        elif edit and edit.edge_sag_m:
            raise ValueError(f"Specify a complete shape for {name}, edge sag requires a blade")
        if d.changes and name not in _ENCLOSURE:
            # The stock slit leaves both end contours intact, even when shifted along X.
            stock_slit = slit is not None and (edit is None or edit.shape is None)
            _inside_shield(d, name, solid.base if stock_slit else solid, pose)
        return Electrode(Body(name, solid, pose), f"E{group:02d}")

    a, b, h = *d.corner_radii_m, d.corner_width_m
    corner = Extrude(Path.polygon((start, a), (stop, b), (stop, b+h), (start, a+h)), h)
    outer = None
    if "outer_inset_m" not in d.inactive_inputs():
        a, b = d.outer_radii_m
        left, right = d._outer_edges_m
        edge = [(left, b), (center, a), (right, b)]
        h = d.auxiliary_thickness_m
        outer = Extrude(Path.polygon(*edge, *((x, z+h) for x, z in reversed(edge))), h)

    for sign, tag in ((1, "plus"), (-1, "minus")):
        # In each blade frame +z points away from the axis, with x along the beam.
        across_y = ((1, 0, 0), (0, 0, sign), (0, -sign, 0))
        across_z = ((1, 0, 0), (0, sign, 0), (0, 0, sign))
        stock = Box(stop-start, 2*w, t)
        yield part(3, "high_y_"+tag, stock, Placement(across_y, (hp, sign*r, 0)))
        yield part(4, "high_z_"+tag, stock, Placement(across_z, (hp, 0, sign*r)))
        for j, side in enumerate((1, -1)):
            u = d.split_half_gap_m
            yield part(7+j, f"side_{tag}_{j}", Box(xh-xl, w-u, t),
                       Placement(across_z, (lp, side*(u+w)/2, sign*r)))
            h = d.corner_width_m
            ny, nz = sign/sqrt(2), side/sqrt(2)
            pose = Placement(((1, 0, 0), (0, ny, -nz), (0, nz, ny)), (0, nz*h/2, -ny*h/2))
            yield part(9, f"corner_{tag}_{j}", corner, pose)
        h = d.auxiliary_thickness_m
        pose = Placement(((1, 0, 0), (0, 0, -sign), (0, sign, 0)), (0, sign*h/2, 0))
        yield part(10, "outer_"+tag, outer, pose)
        yield part(11, "inner_"+tag, Box(d.inner_length_m, h, h),
                   Placement(across_z, (center, 0, sign*(d.inner_radius_m-h/2))))
    stock = Box(xh-xl, 2*w, t)
    yield part(5, "pull", stock, Placement(_EXTRACTION, (lp, r, 0)), slit=d.pull_slit_m)
    push_axes = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
    yield part(6, "push", stock, Placement(push_axes, (lp, -r, 0)))
    a, t = d.shield_half_size_m[0], d.shield_thickness_m
    cap = d._stock(t)
    frames = d.frames
    yield part(12, "entrance", bored(cap, Cylinder(d.entrance_radius_m, t)), frames["entrance"])
    yield part(13, "end", cap, frames["end"])
    for group, name, x0, length in ((14, "low", xl, xh-xl), (15, "high", start, stop-start)):
        shell = d._sleeve(length)
        if group == 14:
            length_x, width_z = d.shield_slit_m
            # Clear both faces of the +y wall without reaching the opposite wall at large thickness.
            cut = Moved(Box(t+min(a, t), width_z, length_x), Placement(translation_m=(a+t/2, 0, center-xl-length_x/2)))
            shell = Boolean("difference", shell.base, (*shell.tools, cut))
        yield part(group, name+"_shield", shell, Placement(YZ_TO_X, (x0, 0, 0)))
    if changes:
        raise ValueError(f"Unknown IP electrode: {', '.join(changes)}")
