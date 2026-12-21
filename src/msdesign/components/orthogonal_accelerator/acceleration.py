"""Piecewise axial OA fields and independent first-order focus."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ...analysis.population import moments
from ...fields.timing import Trigger
from ...fields.wiring import Wiring
from ...fields.accuracy import Refinement, Resolution
from ...geometry.extent import transition
from ...geometry.placement import Placement
from ...tracing.snapshots import SampleStatus
from ...fields.drive import PulseDrive, StaticDrive
from ...fields.electric import AxialField, AxialVoltages
from ...geometry.electrodes import Electrode, IdealGrid
from ...geometry.solids import bore
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import array64, integer, real64, vector


def _groups(count):
    if count < 2:
        raise ValueError("An accelerator needs at least two boundaries")
    return ("repeller", *(f"intermediate_grid_{i}" for i in range(1, count-1)), "exit_grid")


def slope_focus_distance_m(birth_z_m, exit_tof_s, outward_speed_m_s):
    """Drift for zero least-squares arrival slope against initial z. Negative denotes virtual focus."""
    z, t, v = map(array64, (birth_z_m, exit_tof_s, outward_speed_m_s))
    if (z.ndim!=1 or z.size<2 or t.shape!=z.shape or v.shape!=z.shape
            or np.any(v<=0) or np.any(t<=0)):
        raise ValueError("Focus requires forward velocities and times for same population")
    dz = z-z.mean()
    inverse = 1/v
    slope = dz @ (inverse-inverse.mean())
    if slope == 0:
        raise ValueError("No unique zero-slope distance for this sample")
    return float(-(dz @ (t-t.mean())) / slope)


def two_zone_field(*, gaps_m, potentials_v, drift_m):
    first, second = vector(gaps_m, 2)
    left, middle, right = vector(potentials_v, 3)
    drift_m = real64(drift_m)
    if min(first, second) <= 0 or drift_m < 0:
        raise ValueError("Specify finite potentials, positive gaps and nonnegative drift")
    edges = [0.0, first, first + second]
    volts = [left, middle, right]
    if drift_m > 0:
        edges.append(first + second + drift_m)
        volts.append(right)
    return AxialField.from_potentials(edges, volts)


@dataclass(frozen=True)
class Accelerator:
    electrodes: tuple[Electrode, ...]
    planes: tuple[ObservationPlane, ...]
    required_bores: tuple[str, ...] = ()

    def __post_init__(self):
        planes = tuple(self.planes)
        electrodes = tuple(self.electrodes)
        if (tuple(p.name for p in planes) != _groups(len(planes))
                or any(p.normal != (0., 0., 1.) for p in planes)
                or any(a.z_m >= b.z_m for a, b in zip(planes, planes[1:]))):
            raise ValueError("Specify ordered axial OA boundaries with increasing coordinates")
        if any(type(e) is not Electrode for e in electrodes):
            raise ValueError("Specify solid OA electrodes")
        object.__setattr__(self, "electrodes", electrodes)
        object.__setattr__(self, "planes", planes)
        names = tuple(self.required_bores)
        holes = {e.body.name for e in electrodes if bore(e.body.shape) is not None}
        if not set(names) <= holes:
            raise ValueError("Declared beam bore does not match actual hole")
        object.__setattr__(self, "required_bores", names)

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

    @cached_property
    def edges_m(self):
        return tuple(p.z_m for p in self.planes)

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

    def trace(self, source, *, drives, tracer, stop_s):
        field = AxialVoltages(self.edges_m, self.axial_drives(drives))
        return tracer(source, field, planes=self.planes, stop_s=stop_s)

    def extraction_trigger(self, snapshots, *, window_s, placement=Placement()):
        """Rank only first-zone particles by count, normalized spread, centering, then time."""
        first, grid = self.planes[:2]
        widths = first.half_widths_m or (first.radius_m,)*2
        if (widths[0] is None or first.center_m[:2] != grid.center_m[:2]
                or first.half_widths_m != grid.half_widths_m or first.radius_m != grid.radius_m):
            raise ValueError("Extraction requires identical finite coaxial first-zone apertures")
        start, stop = vector(window_s, 2)
        snapshots.source.require_population()
        candidates = np.flatnonzero((snapshots.time_s >= start) & (snapshots.time_s <= stop))
        if not len(candidates) or np.any(snapshots.unresolved[candidates]):
            raise ValueError("Empty or incomplete extraction window")
        center = np.add(first.center_m, grid.center_m)/2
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
            stats = moments((p[inside]-center)/scale, weights=np.ones(n))
            score = (-n, np.trace(stats.covariance), stats.mean @ stats.mean, snapshots.time_s[i])
            if best is None or score < best:
                best = score
        if best is not None:
            return Trigger("retrospective", best[-1], snapshots.time_s[candidates[-1]])


def axial_accelerator(*, edges_m, electrodes=(), required_bores=(), center_m=(0., 0.), half_width_m=None):
    """N axial gaps. The number of ordered boundary planes determines the structure."""
    edges = tuple(edges_m)
    widths = None if half_width_m is None else (half_width_m, half_width_m)
    planes = tuple(ObservationPlane.axial(name, z, center_xy_m=center_m, half_widths_m=widths)
                   for name, z in zip(_groups(len(edges)), edges, strict=True))
    return Accelerator(electrodes, planes, required_bores)
