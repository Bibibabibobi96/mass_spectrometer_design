"""Piecewise axial OA fields and geometry."""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from ...fields.timing import Trigger
from ...fields.wiring import Wiring
from ...fields.accuracy import Refinement, Resolution
from ...geometry.extent import transition
from ...geometry.measurement import Section
from ...geometry.placement import Placement
from ...fields.drive import PulseDrive, StaticDrive
from ...fields.electric import AxialVoltages
from ...geometry.electrodes import Body, Electrode, IdealGrid
from ...geometry.solids import bore
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import integer, real64, real_fields, vector
from .geometry import open_plates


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
        return {("stage", a.name, b.name): Section(Placement(translation_m=(0., 0., (a.z_m+b.z_m)/2)))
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
        return dict.fromkeys([*(p.name for p in self.planes), *(e.group for e in self.electrodes)]).keys()

    def wiring(self, instance):
        return Wiring.direct(instance, self.groups)

    def pulse(self, on_v, off_v, *, start_s, stop_s, period_s=None, count=1):
        """One shared time window. Groups absent from off_v stay at the specified on voltage."""
        if on_v.keys() != self.groups or not off_v or not off_v.keys() <= self.groups:
            raise ValueError("Specify every group once and identify the pulsed subset")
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
class Accelerator(_Axial):
    """Explicit electrodes and observation boundaries for custom stacks."""
    bodies: tuple[Body, ...]
    planes: tuple[ObservationPlane, ...]
    required_bores: tuple[str, ...] = ()
    assignments: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self):
        planes = tuple(self.planes)
        bodies = tuple(self.bodies)
        if (tuple(p.name for p in planes) != _groups(len(planes))
                or any(p.normal != (0., 0., 1.) for p in planes)
                or any(a.z_m >= b.z_m for a, b in zip(planes, planes[1:]))):
            raise ValueError("Specify ordered axial OA boundaries with increasing coordinates")
        if any(type(b) is not Body for b in bodies) or len({b.name for b in bodies}) != len(bodies):
            raise ValueError("Specify distinct solid OA bodies")
        object.__setattr__(self, "bodies", bodies)
        if self.assignments is not None:
            groups = dict(self.assignments)
            if len(groups) != len(self.assignments) or groups.keys() != {b.name for b in bodies}:
                raise ValueError("Assign each OA body once")
            object.__setattr__(self, "assignments", tuple((b.name, groups[b.name]) for b in bodies))
        object.__setattr__(self, "planes", planes)
        names = tuple(self.required_bores)
        holes = {b.name for b in self.bodies if bore(b.shape) is not None}
        if not set(names) <= holes:
            raise ValueError("Declared beam bore does not match actual hole")
        object.__setattr__(self, "required_bores", names)

    @cached_property
    def electrodes(self):
        if self.assignments is None:
            raise ValueError("Missing accelerator assignments")
        groups = dict(self.assignments)
        return tuple(Electrode(b, groups[b.name]) for b in self.bodies)

    @cached_property
    def edges_m(self):
        return tuple(p.z_m for p in self.planes)

    def project_geometry(self, project):
        return replace(self, assignments=None)


def _planes(edges, center, widths, radius):
    return tuple(ObservationPlane.axial(name, z, center_xy_m=center, half_widths_m=widths, radius_m=radius)
                 for name, z in zip(_groups(len(edges)), edges, strict=True))


_SIZE = {"hint": "Full lengths [X, Y] or circle [diameter].",
         "axis_names": lambda size: ("diameter",) if len(size) == 1 else ("x", "y")}


@dataclass(frozen=True, kw_only=True)
class OpenAccelerator(_Axial):
    """One repeller, one ring and ideal grids. Each size is a diameter or full x/y lengths."""
    geometric_inputs_only = True
    edges_m: tuple[float, ...]
    plate_size_m: tuple[float, ...] = field(default=(.012, .012), metadata=_SIZE)
    aperture_size_m: tuple[float, ...] = field(default=(.008, .008), metadata=_SIZE)
    repeller_thickness_m: float = .001
    ring_thickness_m: float = .0005
    electrodes: tuple[Electrode, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for name in ("edges_m", "plate_size_m", "aperture_size_m"):
            object.__setattr__(self, name, tuple(map(real64, getattr(self, name))))
        real_fields(self, "repeller_thickness_m", "ring_thickness_m")
        edges = self.edges_m
        if (len(edges) < 3 or any(a >= b for a, b in zip(edges, edges[1:]))
                or edges[1]+self.ring_thickness_m >= edges[2]):
            raise ValueError("Specify increasing OA boundaries and clearance after the first ring")
        object.__setattr__(self, "electrodes", open_plates(self))

    @property
    def bodies(self):
        return tuple(e.body for e in self.electrodes)

    @property
    def required_bores(self):
        return (self.electrodes[1].body.name,)

    @cached_property
    def planes(self):
        half = tuple(x/2 for x in self.aperture_size_m)
        if len(half) == 1:
            return _planes(self.edges_m, (0., 0.), None, half[0])
        return _planes(self.edges_m, (0., 0.), half, None)


def axial_accelerator(*, edges_m, electrodes=(), required_bores=(), center_m=(0., 0.),
                      half_width_m=None, half_widths_m=None, radius_m=None):
    """N axial gaps. Select one finite aperture or leave all planes unbounded."""
    if half_width_m is not None:
        if half_widths_m is not None:
            raise ValueError("Specify only one rectangular aperture")
        half_widths_m = (half_width_m, half_width_m)
    planes = _planes(tuple(edges_m), center_m, half_widths_m, radius_m)
    electrodes = tuple(electrodes)
    return Accelerator(tuple(e.body for e in electrodes), planes, required_bores,
                       tuple((e.body.name, e.group) for e in electrodes))
