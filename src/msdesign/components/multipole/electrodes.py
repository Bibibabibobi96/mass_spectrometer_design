"""Finite arrays. The mechanical key survives changes to position and wiring."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import combinations
from math import hypot

import numpy as np

from ...fields.drive import Ramp, RFDrive, StaticDrive
from ...fields.accuracy import Refinement, Resolution
from ...fields.symmetry import PotentialSymmetry
from ...fields.wiring import Connection, Wiring
from ...geometry.curves import Path
from ...geometry.electrodes import Electrode
from ...geometry.extent import Extent
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...geometry.stack import AffineLength
from ...geometry.symmetry import Isometry
from ...geometry.shapes import ObservationPlane
from ...geometry.solids import Cylinder
from ...physics.quantities import integer, paired_direction, real64
from .layout import Segment, SegmentStack, rod_body, transverse_gap_m
from .profiles import Contour, Ellipse, Equipotential, Profile, Round
from .path import AlongPath, CircularBend
from .taper import Taper, TiltedRods


def _segment_axis(guide, path):
    if not isinstance(guide.route, AlongPath):
        return True
    index, edge = path
    # At least one segment must stay anchored at each end of the centerline.
    limit = 0. if edge == "start_m" else guide.route.line.length_m
    return (getattr(guide.segments[index], edge) != limit or
            any(i != index and getattr(s, edge) == limit for i, s in enumerate(guide.segments)))


@dataclass(frozen=True)
class RodChange:
    """Replace one profile or adjust its pose about the base in instrument-local axes."""

    name: str
    profile: Profile | None = None
    adjustment: Placement = Placement()

    def __post_init__(self):
        if isinstance(self.profile, Path):
            object.__setattr__(self, "profile", Contour(self.profile))


@dataclass(frozen=True)
class Multipole:
    suggested_metrics = (
        ("field_quality", ("angular_modes", "axial_gradient", "transverse_center", "radial_dependence")),
        ("guiding", ("lower_modes", "rf_minimum", "effective_depth", "transmission", "losses")),
        ("filtering", ("quadrupole", "order_6", "order_10", "dipole", "stability", "mass_window")),
        ("taper", ("local_aperture", "main_mode", "axial_force", "radial_confinement")),
        ("bend", ("inner_outer_difference", "transverse_center", "mode_coupling")),
        ("cooling", ("energy_spread", "emittance", "extraction")),
        ("fringe", ("axial_gradient", "transverse_impulse")),
        ("alignment", ("dipole", "transverse_center", "symmetry_residual")),
    )

    order: int
    aperture_m: float
    sizing: Profile | AffineLength
    segments: tuple[Segment, ...] | SegmentStack = field(default=(), metadata={
        "sweep": _segment_axis, "axis_names": lambda rows: (s.name for s in rows) if isinstance(rows, tuple) and rows and rows[0].name else None})
    angle_rad: float = 0.
    changes: tuple[RodChange, ...] = field(default=(), metadata={
        "electrode_changes": True, "axis_names": lambda rows: (r.name for r in rows)})
    connections: tuple[tuple[str, str], ...] | None = ()
    route: Taper | AlongPath | CircularBend | None = None

    @cached_property
    def banks(self):
        if isinstance(self.route, CircularBend):
            if self.segments:
                raise ValueError("A circular bend determines its own segment lengths")
            return self.route.banks()
        if isinstance(self.segments, SegmentStack):
            if isinstance(self.route, AlongPath):
                raise ValueError("Give explicit stations on a custom guide")
            return self.segments.banks()
        return self.segments

    @property
    def editable_electrodes(self):
        return tuple(b.name for b in self.bodies)

    @cached_property
    def profile(self):
        if isinstance(self.sizing, AffineLength):
            return Round(self.sizing.at(self.aperture_m))
        return self.sizing

    @cached_property
    def _uses_sizing(self):
        return sum(c.profile is not None for c in self.changes) < sum(len(s.sites) or 2*self.order for s in self.banks)

    @cached_property
    def _profiles(self):
        changed = tuple(c.profile for c in self.changes if c.profile is not None)
        return (self.profile, *changed) if self._uses_sizing else changed

    def inactive_inputs(self):
        inactive = set()
        if not self._uses_sizing:
            inactive.add("sizing")
        if all(isinstance(p, Contour) and p.mode == "absolute" for p in self._profiles):
            inactive.add("aperture_m")
        if isinstance(self.route, CircularBend):
            inactive.add("segments")
        return inactive

    def with_bend(self, radius_m, sweep_rad, *, inlet_m=0., outlet_m=0., gap_m=0.):
        """Replace the centerline and bank limits, keeping the same poles and connections."""
        if any(s.sites for s in self.banks) or isinstance(self.route, Taper) or (
                isinstance(self.route, AlongPath) and self.route.spans is not None):
            raise ValueError("Choose a regular planar guide for a circular bend")
        route = CircularBend(radius_m, sweep_rad, inlet_m, outlet_m, gap_m, "" if gap_m else self.banks[0].name)
        if len(self.banks) > 1 and tuple(s.name for s in self.banks) != tuple(s.name for s in route.banks()):
            raise ValueError("Preserve the existing supply segments or start with a single bank")
        return replace(self, route=route, segments=())

    def __post_init__(self):
        n, r = integer(self.order), real64(self.aperture_m)
        object.__setattr__(self, "order", n)
        object.__setattr__(self, "aperture_m", r)
        object.__setattr__(self, "angle_rad", real64(self.angle_rad))
        if not isinstance(self.segments, SegmentStack):
            object.__setattr__(self, "segments", tuple(self.segments))
        if isinstance(self.sizing, Path):
            object.__setattr__(self, "sizing", Contour(self.sizing))
        object.__setattr__(self, "changes", tuple(self.changes))
        if self.connections is not None:
            object.__setattr__(self, "connections", tuple((k, v) for k, v in self.connections))
        names = {s.name for s in self.banks}
        if (n < 2 or r <= 0 or not names or len(names) != len(self.banks)
                or len(names) > 1 and "" in names):
            raise ValueError("Require order >= 2, positive aperture and distinct segment names")
        if self.route is not None:
            if (type(self.route) not in (Taper, AlongPath, CircularBend) or type(self.profile) is not Round
                    or any(c.profile is not None for c in self.changes)):
                raise ValueError("A routed array requires round profiles")
            if self.layout is None:
                raise ValueError("Missing physical route")
        if any(not 0 <= i < 2*n for s in self.banks for i in s.sites):
            raise ValueError("Site outside the array")
        if self._uses_sizing and not isinstance(self.profile, Contour):
            if transverse_gap_m(n, r, self.profile) <= 0:
                raise ValueError("Adjacent electrodes intersect or touch")
        if self.contour_radius_m is not None and self.contour_radius_m <= 0:
            raise ValueError("Custom profile blocks the axis")
        # A regular design needs no CAD or mesh. Check changed and staggered rods
        # by body identity rather than assuming equal segment intervals.
        for i, s in enumerate(self.banks):
            for other in self.banks[:i]:
                if (max(s.start_m, other.start_m) <= min(s.stop_m, other.stop_m)
                        and (not s.sites or not other.sites or set(s.sites).intersection(other.sites))):
                    raise ValueError("Overlapping nominal intervals on the same rod")
        if self.connections:
            if {k for k, _ in self.connections} != {e.body.name for e in self.electrodes}:
                raise ValueError("Connections must cover each body")
        if self.changes or any(s.sites for s in self.banks):
            if self.circular_gap_m is not None and self.circular_gap_m <= 0:
                raise ValueError("Rod segments intersect or touch")

    @cached_property
    def layout(self):
        route = self.route.path if isinstance(self.route, CircularBend) else self.route
        return route.resolve(self) if route is not None else None

    @cached_property
    def contour_radius_m(self):
        """Nominal inscribed circle across custom profiles, before adjustment or staggering."""
        radii = [p.clearance_m(self.aperture_m) if isinstance(p, Contour) else self.aperture_m
                 for p in self._profiles]
        return None if None in radii else min(radii)

    def _adjust(self, body, segment, site, delta):
        pose = body.placement
        shift = delta.translation_m
        if self.route:
            # Boolean and swept solids need not be based at the rod entrance.
            z = segment.start_m
            if isinstance(self.layout, TiltedRods):
                radius = self.layout.section(z).axis_radius_m
                frame = Placement(translation_m=(0., 0., z))
            else:
                frame, aperture = self.section(z)
                radius = aperture+self.profile.radius_m
            x, y = paired_direction(self.order, site, self.angle_rad)
            arm = pose.translation_m-frame.position((radius*x, radius*y, 0.))
            shift = shift+(delta.rotation @ arm-arm)
        return replace(body, placement=Placement(delta.rotation @ pose.rotation, pose.translation_m+shift))

    @cached_property
    def bodies(self):
        changes = {c.name: c for c in self.changes}
        if len(changes) != len(self.changes):
            raise ValueError("Duplicate change or connection")
        contours = {}
        result = []
        for segment in self.banks:
            for i in segment.sites or range(2*self.order):
                key = segment.label(f"rod_{i}")
                edit = changes.pop(key, None)
                profile = edit.profile if edit and edit.profile is not None else self.profile
                if type(profile) is Equipotential:
                    if profile not in contours:
                        contours[profile] = profile.contour(self.order, self.aperture_m)
                    profile = contours[profile]
                body = (self.layout.body(self, segment, i) if self.route else
                        rod_body(self.order, i, self.angle_rad, segment, self.aperture_m, profile))
                if edit:
                    body = self._adjust(body, segment, i, edit.adjustment)
                result.append(body)
        if changes:
            raise ValueError("Unknown rod in change or connection")
        return tuple(result)

    @cached_property
    def electrodes(self):
        if self.connections is None:
            raise ValueError("Missing rod connections")
        groups = dict(self.connections)
        if len(groups) != len(self.connections):
            raise ValueError("Duplicate connection")
        if not groups:
            groups = {s.label(f"rod_{i}"): s.polarity(i)[0] for s in self.banks
                      for i in s.sites or range(2*self.order)}
        if groups.keys() != {b.name for b in self.bodies}:
            raise ValueError("Unknown rod in change or connection")
        return tuple(Electrode(b, groups[b.name]) for b in self.bodies)

    @cached_property
    def circular_gap_m(self):
        """Actual minimum over parallel round solids including axial gaps, or unavailable."""
        if self.route:
            return None
        if not self.changes and type(self.profile) is Round and not any(s.sites for s in self.banks):
            intervals = sorted(self.banks, key=lambda s: s.start_m)
            return min([transverse_gap_m(self.order, self.aperture_m, self.profile),
                        *(b.start_m-a.stop_m for a, b in zip(intervals, intervals[1:]))])
        bodies = self.bodies
        if any(type(b.shape) is not Cylinder or b.placement.rotation[2,2] != 1
               or np.any(b.placement.rotation[2,:2]) for b in bodies):
            return None
        best = None
        for a, b in combinations(bodies, 2):
            x, y, z = b.placement.translation_m - a.placement.translation_m
            radial = hypot(x, y)-a.shape.radius_m-b.shape.radius_m
            axial = max(z-a.shape.length_m, -z-b.shape.length_m)
            gap = hypot(max(radial, 0.), max(axial, 0.))
            best = gap if best is None else min(best, gap)
        return best

    @property
    def start_m(self):
        return min(s.start_m for s in self.banks)

    @property
    def stop_m(self):
        return max(s.stop_m for s in self.banks)

    def section(self, station_m):
        """Transported reference frame and nominal aperture at a design station."""
        s = real64(station_m)
        if not self.start_m <= s <= self.stop_m:
            raise ValueError("Outside guide")
        r = self.contour_radius_m
        if isinstance(self.layout, AlongPath):
            pose, offset = self.layout.section(s)
            return pose, r+offset
        if isinstance(self.layout, TiltedRods):
            r = self.layout.section(s).aperture_m
        return Placement(translation_m=(0., 0., s)), r

    def path_section(self, fraction):
        f = real64(fraction)
        return Section(*self.section((1-f)*self.start_m+f*self.stop_m))

    @property
    def measurement_sites(self):
        stations = {"center": (self.start_m+self.stop_m)/2}
        segments = sorted(self.banks, key=lambda s: s.start_m)
        for s in segments:
            if s.name:
                stations.update({("start", s.name): s.start_m, ("stop", s.name): s.stop_m,
                                 ("segment", s.name): (s.start_m+s.stop_m)/2})
        # A staggered break at one pole is not a full bank gap.
        if not self.changes and not any(s.sites for s in segments):
            for a, b in zip(segments, segments[1:]):
                if b.start_m > a.stop_m:
                    stations["gap", a.name, b.name] = (a.stop_m+b.start_m)/2
        if isinstance(self.layout, AlongPath):
            edges = self.route.line.span_edges_m
            # A station index only has meaning within the same ordered span layout.
            layout = "/".join(type(s).__name__ for s in self.route.line.path.segments)
            layout = f"{layout}/{len(edges)-1}"
            for i, (a, b) in enumerate(zip(edges, edges[1:])):
                if i:
                    stations["junction", str(i), layout] = a
                stations["span", str(i), layout] = (a+b)/2
        return {key: Section(*self.section(z)) for key, z in stations.items()}

    def section_plane(self, station_m, *, name, instance="default", placement=Placement()):
        """Keep the transported transverse axes when observing a circular aperture."""
        pose, radius = self.section(station_m)
        frame = placement.compose(pose)
        return frame, ObservationPlane(name, frame.translation_m, instance,
                                       normal=frame.rotation[:, 2], radius_m=radius)

    @cached_property
    def _ends(self):
        return (self.section_plane(self.start_m, name="entrance"), self.section_plane(self.stop_m, name="exit"))

    @property
    def planes(self):
        return tuple(plane for _, plane in self._ends)

    @property
    def frames(self):
        return {plane.name: pose for pose, plane in self._ends}

    def with_aperture(self, radius_m, *, keep):
        r = real64(radius_m)
        if self.route or not self._uses_sizing or type(self.profile) is not Round or keep not in ("rod_radius", "ratio"):
            raise ValueError("Choose fixed rod radius or ratio for round rods")
        sizing = AffineLength(self.profile.radius_m/self.aperture_m) if keep == "ratio" else self.profile
        return replace(self, aperture_m=r, sizing=sizing)

    def fixed_section(self):
        """Freeze only the aperture-to-section relation for one geometry evaluation."""
        return replace(self, sizing=self.profile) if isinstance(self.sizing, AffineLength) else self

    def refinements(self, *, divisions, fringe_m):
        n, fringe = integer(divisions), real64(fringe_m)
        if n <= 0 or fringe < 0:
            raise ValueError("Specify positive divisions and nonnegative fringe")
        gap = self.circular_gap_m
        if gap is not None:
            feature = min(b.shape.radius_m for b in self.bodies)
        elif not self.changes and len(self.banks) == 1 and type(self.profile) in (Ellipse, Equipotential):
            gap = transverse_gap_m(self.order, self.aperture_m, self.profile)
            feature = (min(self.profile.radial_m, self.profile.tangential_m)
                       if type(self.profile) is Ellipse else self.aperture_m/(self.order-1))
        else:
            raise ValueError("Specify measured clearance and refinement for this layout")
        h = min(self.aperture_m, feature, gap)/n
        low, high = np.stack([b.bounds_m for b in self.bodies], axis=1)
        pad = np.array([0., 0., fringe])
        region = Extent(low.min(axis=0)-pad, high.max(axis=0)+pad)
        return (Refinement(("local", "rods"), region, Resolution.isotropic(h)),)

    def half_turn(self, placement=Placement(), *, common_v=0.):
        """A candidate about the guide axis. Verify the whole problem before any projection."""
        if isinstance(self.layout, AlongPath):
            raise ValueError("Local sections along a bend do not define a global half turn")
        r = placement.rotation @ np.diag([-1., -1., 1.]) @ placement.rotation.T
        t = placement.translation_m
        sign = (-1)**self.order
        return PotentialSymmetry(Isometry(r, t-r@t), sign, StaticDrive((1-sign)*real64(common_v)))

    def balanced_mode(self, instance):
        if self.connections != ():
            raise ValueError("Explicit connections need their own wiring")
        return {(instance, group): sign for segment in self.banks
                for group, sign in segment.pairs(self.order)}

    def wiring(self, instance):
        """Default controls. Explicit groups are individually addressable."""
        if self.connections is None:
            raise ValueError("Missing rod connections")
        if self.connections:
            return Wiring.direct(instance, dict.fromkeys(e.group for e in self.electrodes))
        if len(self.banks) == 1:
            return Wiring({k: Connection(0., {(instance, "rf"): v, (instance, "dc"): v})
                           for k, v in self.balanced_mode(instance).items()})
        return Wiring({(instance, group): Connection(0., {
            (instance, "rf"): sign, (instance, s.label("common")): 1.})
            for s in self.banks for group, sign in s.pairs(self.order)})

    def balanced_response(self, instance):
        if len(self.banks) != 1:
            raise ValueError("A single response cannot represent independent segment platforms")
        mode = (instance, "balanced")
        rows = {k: Connection(0., {mode: sign}) for k, sign in self.balanced_mode(instance).items()}
        return Wiring(rows), Wiring({mode: Connection(0., {(instance, "rf"): 1., (instance, "dc"): 1.})})

    def group_drives(self, instance, rf, *, common_v=None, differential_v=0.):
        if len(self.banks) != 1 or self.connections:
            raise ValueError("Use the full wiring for segmented or independent drives")
        if type(rf) is not RFDrive:
            raise ValueError("Explicit RF drive required")
        dc = differential_v if type(differential_v) is Ramp else StaticDrive(differential_v)
        fixed = self.wiring(instance)
        drives = {(instance, "rf"): rf, (instance, "dc"): dc}
        if common_v is not None:
            common = instance, "common"
            fixed = fixed.referenced_to(common)
            drives[common] = StaticDrive(common_v)
        return fixed.bind(drives)

    def ratio_scan(self, instance, rf, *, dc_per_peak, common_v=None):
        """One ramp sets the RF envelope and the signed differential DC during flight."""
        if type(rf) is not RFDrive or type(rf.amplitude_v) is not Ramp or rf.stop_s is not None:
            raise ValueError("Ratio scan requires untruncated RF amplitude ramp")
        a, k = rf.amplitude_v, real64(dc_per_peak)
        dc = Ramp(a.start_s, a.stop_s, k*a.start_v, k*a.stop_v, a.shape)
        return self.group_drives(instance, rf, common_v=common_v, differential_v=dc)

    def project_geometry(self, project):
        return replace(self, connections=None)


def round_rods(order, aperture_m, rod_radius_m, start_m, stop_m, *, angle_rad=0.):
    return Multipole(order, aperture_m, Round(rod_radius_m), (Segment("", start_m, stop_m),), angle_rad)
