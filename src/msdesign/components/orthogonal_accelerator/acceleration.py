"""Piecewise axial OA fields and geometry."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ...fields.timing import Trigger
from ...fields.wiring import Connection, Wiring
from ...fields.accuracy import Refinement, Resolution
from ...geometry.extent import Extent, transition
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...fields.drive import PulseDrive, StaticDrive
from ...fields.electric import AxialVoltages
from ...geometry.electrodes import Electrode, IdealGrid
from ...geometry.shapes import ObservationPlane
from ...geometry.stack import GRID_SIZES, ordered_values, plane_size, ring_names, ring_sizes, size_axes, stack_feature_m
from ...physics.quantities import integer, real64, real_fields, vector
from .geometry import shielded_plates


def _groups(count):
    if count < 2:
        raise ValueError("An accelerator needs at least two boundaries")
    return ("repeller", *(f"intermediate_grid_{i}" for i in range(1, count-1)), "exit_grid")


class _Axial:
    suggested_metrics = (
        ("acceleration", ("stage_drop", "gradient_uniformity", "time_focus")),
    )

    @property
    def measurement_sites(self):
        return {("stage", a.name, b.name): Section(Placement(translation_m=np.add(a.center_m, b.center_m)/2))
                for a, b in zip(self.planes, self.planes[1:])}

    def refinements(self, *, divisions, fringe_m):
        n = integer(divisions)
        if n <= 0:
            raise ValueError("Gap divisions must be positive")
        return tuple(Refinement(("local", b.name), transition(a, b, margin_m=fringe_m),
                                Resolution.isotropic((b.z_m-a.z_m)/n))
                     for a, b in zip(self.planes, self.planes[1:]))

    @property
    def ideal_grids(self):
        return tuple(IdealGrid(plane, plane.name) for plane in self.planes[1:])

    @property
    def frames(self):
        return {p.name: Placement(translation_m=p.center_m) for p in self.planes}

    @property
    def groups(self):
        return dict.fromkeys([*(e.group for e in self.electrodes), *(p.name for p in self.planes)]).keys()

    @property
    def inputs(self):
        return self.groups

    def wiring(self, instance):
        return Wiring.direct(instance, self.inputs)

    def pulse(self, on_v, off_v, *, start_s, stop_s, period_s=None, count=1):
        """One shared time window. Inputs absent from off_v stay at the specified on voltage."""
        if on_v.keys() != self.inputs or not off_v or not off_v.keys() <= self.inputs:
            raise ValueError("Specify every independent input once and identify the pulsed subset")
        result = {k: StaticDrive(v) for k, v in on_v.items()}
        for k, v in off_v.items():
            pulse = PulseDrive(real64(on_v[k])-real64(v), start_s, stop_s, v, period_s, count)
            result[k] = pulse if pulse.amplitude_v else StaticDrive(v)
        return result

    def axial_drives(self, drives):
        if drives.keys() != {p.name for p in self.planes}:
            raise ValueError("Ideal axial model requires exactly the ordered plane drives")
        return tuple(drives[p.name] for p in self.planes)

    def axial_inputs(self, drives):
        return dict(field=AxialVoltages(self.edges_m, self.axial_drives(drives)), planes=self.planes)

    def extraction_trigger(self, snapshots, *, window_s, placement=Placement()):
        """Rank only first-zone particles by count, normalized spread, centering, then time."""
        from ...tracing.snapshots import SampleStatus
        from ...analysis.statistics import moments
        first, grid = self.planes[:2]
        widths = first.half_widths_m or (first.radius_m,)*2
        if (widths[0] is None or first.center_m[:2] != grid.center_m[:2]
                or first.width_axis != grid.width_axis or first.inner_radius_m != grid.inner_radius_m
                or first.half_widths_m != grid.half_widths_m or first.radius_m != grid.radius_m):
            raise ValueError("Extraction requires identical finite coaxial first-zone apertures")
        start, stop = vector(window_s, 2)
        snapshots.source.require_population()
        candidates = np.flatnonzero((snapshots.time_s >= start) & (snapshots.time_s <= stop))
        if not len(candidates) or np.any(snapshots.unresolved[candidates]):
            raise ValueError("Empty or incomplete extraction window")
        center = np.add(first.center_m, grid.center_m)/2
        frame = Placement(first.placement.rotation, center)
        scale = (*widths, (grid.z_m-first.z_m)/2)
        order = np.argsort(snapshots.parent_rows)
        best = None
        for i in candidates:
            present = order[snapshots.status[i, order] == SampleStatus.PRESENT]
            if not len(present):
                continue
            p = placement.local_position(snapshots.position_m[i, present])
            inside = first.in_aperture(p) & (p[:, 2] > first.z_m) & (p[:, 2] < grid.z_m)
            n = int(inside.sum())
            if not n or best is not None and n < -best[0]:
                continue
            stats = moments(frame.local_position(p[inside])/scale, weights=np.ones(n))
            score = (-n, np.trace(stats.covariance), stats.mean @ stats.mean, snapshots.time_s[i])
            if best is None or score < best:
                best = score
        if best is not None:
            return Trigger("retrospective", best[-1], snapshots.time_s[candidates[-1]])


@dataclass(frozen=True)
class AxialAccelerator(_Axial):
    """Only the ideal axial boundaries. This reference has no physical electrodes."""
    geometric_inputs_only = True
    planes: tuple[ObservationPlane, ...]
    electrodes = bodies = required_bores = ()

    def __post_init__(self):
        planes = tuple(self.planes)
        if (tuple(p.name for p in planes) != _groups(len(planes))
                or any(p.normal != (0., 0., 1.) for p in planes)
                or any(a.z_m >= b.z_m for a, b in zip(planes, planes[1:]))):
            raise ValueError("Specify ordered axial OA boundaries with increasing coordinates")
        object.__setattr__(self, "planes", planes)

    @cached_property
    def edges_m(self):
        return tuple(p.z_m for p in self.planes)


def _planes(edges, center, widths, radius):
    return tuple(ObservationPlane.axial(name, z, center_xy_m=center, half_widths_m=widths, radius_m=radius)
                 for name, z in zip(_groups(len(edges)), edges, strict=True))


def _size_metadata(*axes):
    return {"hint": f"Full lengths [{', '.join(axes).upper()}] or circle [diameter].",
            "axis_names": lambda size: size_axes(size, axes)}


@dataclass(frozen=True, kw_only=True)
class ShieldedAccelerator(_Axial):
    """Repeller, rings and ideal grids inside a side-entry shield at local reference potential."""
    geometric_inputs_only = True
    edges_m: tuple[float, ...]
    plate_size_m: tuple[float, ...] = field(default=(.012, .012), metadata=_size_metadata("x", "y"))
    aperture_size_m: tuple[float, ...] = field(default=(.008, .008), metadata=_size_metadata("x", "y"))
    repeller_thickness_m: float = .001
    ring_thickness_m: float = .0005
    shield_gap_m: float = field(default=.001, metadata={"hint": "Radial or X clearance. Y follows unless specified."})
    shield_y_gap_m: float | None = field(default=None, metadata={"hint": "Independent Y clearance for rectangular plates."})
    shield_thickness_m: float = field(default=.001, metadata={"hint": "Side wall thickness."})
    rear_gap_m: float | None = None
    rear_thickness_m: float | None = None
    shield_setback_m: float = field(default=0., metadata={"hint": "Distance back from the exit grid to the open rim."})
    port_size_m: tuple[float, ...] = field(default=(.003, .001), metadata=_size_metadata("y", "z"))
    port_offset_m: tuple[float, float] = field(default=(0., 0.), metadata={
        "hint": "From the middle of the first gap.", "axis_names": lambda size: ("y", "z")})
    center_m: tuple[float, float] = (0., 0.)
    ring_centers_m: tuple[float, ...] = field(default=(), metadata={
        "axis_keys": lambda obj: obj.ring_keys,
        "hint": "Empty for a frame at grid 1. Supply ordered Z centers instead for individually biased rings."})
    ring_keys: tuple[str, ...] = field(default=(), metadata={
        "advanced": True, "hint": "One key per center in axial order. Preserve existing keys when inserting a ring."})
    grid_sizes_m: tuple[tuple[str, tuple[float, ...]], ...] = field(default=(), metadata=GRID_SIZES)
    ring_sizes_m: tuple[tuple[str, float | None, tuple[float, ...] | None], ...] = field(default=(), metadata={
        "advanced": True, "axis_names": lambda rows: (
            (name, ("name", "thickness", ("aperture", size_axes(size)))) for name, _, size in rows),
        "hint": 'Per independent ring ["ring_0001", thickness, [diameter] or [X, Y]]. Use null to inherit.'})
    electrodes: tuple[Electrode, ...] = field(init=False, repr=False, compare=False)
    entrance: Placement = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for name in ("edges_m", "plate_size_m", "aperture_size_m", "port_size_m", "ring_centers_m"):
            object.__setattr__(self, name, tuple(map(real64, getattr(self, name))))
        object.__setattr__(self, "center_m", vector(self.center_m, 2))
        real_fields(self, "repeller_thickness_m", "ring_thickness_m", "shield_gap_m",
                    "shield_thickness_m", "shield_setback_m")
        object.__setattr__(self, "port_offset_m", vector(self.port_offset_m, 2))
        edges = self.edges_m
        if len(edges) < 3 or any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError("Specify increasing OA boundaries")
        if self.shield_y_gap_m is not None and (len(self.plate_size_m) != 2 or real64(self.shield_y_gap_m) <= 0):
            raise ValueError("A separate positive Y gap requires a rectangular OA shield")
        if self.rear_gap_m is None:
            object.__setattr__(self, "rear_gap_m", self.shield_gap_m)
        if self.rear_thickness_m is None:
            object.__setattr__(self, "rear_thickness_m", self.shield_thickness_m)
        real_fields(self, "rear_gap_m", "rear_thickness_m")
        if min(self.shield_gap_m, self.shield_thickness_m, self.rear_gap_m, self.rear_thickness_m) <= 0 or self.shield_setback_m < 0:
            raise ValueError("Specify positive OA shield gap and thickness and nonnegative setback")
        if self.ring_thickness_m <= 0:
            raise ValueError("Ring thickness must be positive")
        groups = _groups(len(edges))
        names = ring_names(self.ring_keys, (f"ring_{i+1:04d}" for i in range(len(self.ring_centers_m))),
                           (*groups, "grounded_shield", "shield_wall", "shield_rear_cap", "entrance"))
        object.__setattr__(self, "ring_keys", names)
        grids = ordered_values(self.grid_sizes_m, groups[1:], lambda size: tuple(map(real64, size)))
        object.__setattr__(self, "grid_sizes_m", grids)
        sizes = ring_sizes(self.ring_sizes_m, names, opening=lambda size: tuple(map(real64, size)))
        object.__setattr__(self, "ring_sizes_m", sizes)
        electrodes, entrance = shielded_plates(self, names)
        object.__setattr__(self, "electrodes", electrodes)
        object.__setattr__(self, "entrance", entrance)

    def inactive_inputs(self):
        inactive = set()
        if (self.ring_centers_m and len(self.ring_sizes_m) == len(self.ring_centers_m)
                and all(t is not None for _, t, _ in self.ring_sizes_m)):
            inactive.add("ring_thickness_m")
        if len(self.plate_size_m) == 1:
            inactive.add("shield_y_gap_m")
        return inactive

    def refinements(self, *, divisions, fringe_m):
        """Include axial ring widths and clearances, including unequal adjacent thicknesses."""
        result = []
        rings = [b for b in self.bodies if b.name in self.required_bores]
        base = super().refinements(divisions=divisions, fringe_m=fringe_m)
        for spec, a, b in zip(base, self.planes[:-1], self.planes[1:], strict=True):
            intervals = [r for r in rings if a.z_m <= r.placement.translation_m[2] < b.z_m]
            if intervals:
                feature = stack_feature_m(a.z_m, b.z_m, intervals)
                ring_box = Extent.around([p for r in intervals for p in r.bounds_m], margin_m=fringe_m)
                box = Extent.around((*spec.region.corners_m, *ring_box.corners_m))
                spec = Refinement(spec.owner, box, Resolution.isotropic(feature/divisions))
            result.append(spec)
        return tuple(result)

    @property
    def frames(self):
        return {**super().frames, "entrance": self.entrance}

    @property
    def inputs(self):
        return dict.fromkeys(g for g in self.groups if g != "grounded_shield").keys()

    def wiring(self, instance):
        direct = super().wiring(instance)
        return Wiring({**direct.rows, (instance, "grounded_shield"): Connection(0., {})})

    @property
    def bodies(self):
        return tuple(e.body for e in self.electrodes)

    @property
    def required_bores(self):
        return tuple(e.body.name for e in self.electrodes if e.group not in {"repeller", "grounded_shield"})

    @cached_property
    def planes(self):
        sizes = dict(self.grid_sizes_m)
        return tuple(ObservationPlane.axial(name, z, center_xy_m=self.center_m,
                                            **plane_size(sizes.get(name, self.aperture_size_m)))
                     for name, z in zip(_groups(len(self.edges_m)), self.edges_m, strict=True))


def axial_accelerator(*, edges_m, center_m=(0., 0.),
                      half_width_m=None, half_widths_m=None, radius_m=None):
    """N axial gaps. Select one finite aperture or leave all planes unbounded."""
    if half_width_m is not None:
        if half_widths_m is not None:
            raise ValueError("Specify only one rectangular aperture")
        half_widths_m = (half_width_m, half_width_m)
    planes = _planes(tuple(edges_m), center_m, half_widths_m, radius_m)
    return AxialAccelerator(planes)
