"""Piecewise axial OA fields and independent first-order focus."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

import numpy as np

from ...analysis.population import moments
from ...fields.timing import Trigger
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


_ZONE_GROUPS = ("repeller", "intermediate_grid_1", "intermediate_grid_2", "exit_grid")


def focus_distance_m(birth_z_m, exit_tof_s, outward_speed_m_s):
    """Drift for zero least-squares arrival slope against initial z. Negative denotes virtual focus."""
    z, t, v = map(array64, (birth_z_m, exit_tof_s, outward_speed_m_s))
    if (z.ndim!=1 or z.size<2 or t.shape!=z.shape or v.shape!=z.shape
            or np.any(v<=0) or np.any(t<=0)):
        raise ValueError("Focus requires forward velocities and times for same population")
    dz = z-z.mean()
    inverse = 1/v
    slope = dz @ (inverse-inverse.mean())
    if slope == 0:
        raise ValueError("No unique first-order time focus")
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
class ThreeZone:
    electrodes: tuple[Electrode, ...]
    potentials_v: Mapping[str, float]
    planes: tuple[ObservationPlane, ...]
    required_bores: tuple[str, ...] = ()

    def __post_init__(self):
        planes = tuple(self.planes)
        electrodes = tuple(self.electrodes)
        groups = {name: real64(value) for name, value in self.potentials_v.items()}
        if (tuple(p.name for p in planes) != _ZONE_GROUPS
                or any(p.instance != "oa" or p.normal != (0., 0., 1.) for p in planes)):
            raise ValueError("Three-zone OA requires four ordered axial planes")
        if not set(_ZONE_GROUPS).issubset(groups) or any(e.group not in groups for e in electrodes):
            raise ValueError("Specify all grid and solid potentials")
        if any(a.z_m >= b.z_m for a, b in zip(planes, planes[1:])):
            raise ValueError("Three-zone OA axial coordinates must increase")
        object.__setattr__(self, "electrodes", electrodes)
        object.__setattr__(self, "planes", planes)
        object.__setattr__(self, "potentials_v", MappingProxyType(groups))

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

    @cached_property
    def field(self) -> AxialField:
        values = [self.potentials_v[name] for name in _ZONE_GROUPS]
        return AxialField.from_potentials(self.edges_m, values)

    def trace(self, source, *, tracer, stop_s, drives=None):
        field = AxialVoltages(self.edges_m, self.voltage_drives(drives)) if drives else self.field
        return tracer(source, field, planes=self.planes, stop_s=stop_s)

    def pulse(self, off_v, *, start_s, stop_s, period_s=None, count=1):
        """One shared time window. Unlisted groups retain their nominal potentials."""
        if not off_v or not off_v.keys() <= self.potentials_v.keys():
            raise ValueError("Specify off voltages for actual potential groups")
        result = {}
        for k, v in off_v.items():
            pulse = PulseDrive(self.potentials_v[k]-real64(v), start_s, stop_s, v, period_s, count)
            result[k] = pulse if pulse.amplitude_v else StaticDrive(v)
        return result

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

    def require_drives(self, drives):
        if not drives.keys() <= self.potentials_v.keys() or any(
            type(d) not in (StaticDrive, PulseDrive) for d in drives.values()
        ):
            raise ValueError("Specify static or pulse drives for existing OA groups")

    def group_drives(self, drives):
        self.require_drives(drives)
        return {k: drives[k] if k in drives else StaticDrive(v) for k, v in self.potentials_v.items()}

    def voltage_drives(self, drives):
        unsupported = set(drives) - set(_ZONE_GROUPS)
        if unsupported:
            raise ValueError(f"Unbound axial OA groups {', '.join(sorted(unsupported))}")
        groups = self.group_drives(drives)
        return tuple(groups[k] for k in _ZONE_GROUPS)


def three_zone(*, edges_m, potentials_v, electrodes=(), required_bores=(), center_m=(0., 0.), half_width_m=None,
               other_potentials_v=None):
    """Three absolute axial intervals. Ideal grids are planes; frames may be supplied."""
    widths = None if half_width_m is None else (half_width_m, half_width_m)
    planes = tuple(ObservationPlane.axial(name, z, instance="oa", center_xy_m=center_m, half_widths_m=widths)
                   for name, z in zip(_ZONE_GROUPS, edges_m, strict=True))
    groups = dict(other_potentials_v or {})
    for name, value in zip(_ZONE_GROUPS, potentials_v, strict=True):
        if name in groups and real64(groups[name]) != real64(value):
            raise ValueError(f"Conflicting potential for {name}")
        groups[name] = value
    return ThreeZone(electrodes, groups, planes, required_bores)
