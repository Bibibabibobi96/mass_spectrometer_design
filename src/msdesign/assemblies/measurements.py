"""Bind only selected physical sites. Neither placement nor wiring defines a route."""

from dataclasses import dataclass, field, replace

import numpy as np

from .assembly import as_assembly, renamed_path
from ..geometry.centerline import Centerline
from ..geometry.measurement import Section
from ..geometry.placement import Placement, unit_vector
from ..physics.quantities import array64, boolean, real64
from ..measurement.acquisition import ReadoutGroup


def readout_group(design, name, inputs, *, instance="part", responses=(), external=()):
    """Resolve pickups on demand. An implicit process belongs to the calibrated physical owner."""
    group = ReadoutGroup(name, inputs)
    installed = as_assembly(design, instance=instance).instances
    external = tuple(external)
    available = set(external)
    if (len(external) != len(available) or not available <= set(group.inputs)
            or any(key in installed for key, _ in external)):
        raise ValueError("Specify exact external inputs distinct from installed paths")
    for response in responses:
        effects = response.scope.effects
        if any(key not in installed for key, _ in effects):
            raise ValueError("Bind every calibrated process to an installed owner")
        available.update((effects[-1][0], out.channel) for row in response.rows for out in row)
    checked = set()
    for key, channel in group.inputs:
        if (key, channel) not in available and key in installed and key not in checked:
            checked.add(key)
            available.update((key, e.terminals[0]) for e in getattr(installed[key][0], "electrodes", ())
                             if len(e.terminals) == 1)
        if (key, channel) not in available:
            raise ValueError(f"Unknown installed pickup or calibrated output: {key}/{channel}")
    return group


def sites(part):
    """Component-local frames plus optional measurement-only features, without a mesh."""
    result = {k: Section(p) for k, p in getattr(part, "frames", {}).items()}
    for p in getattr(part, "planes", ()):
        frame = result[p.name].frame if p.name in result else p.placement
        if (not np.array_equal(frame.translation_m, p.center_m)
                or not np.allclose(frame.rotation[:, 2], p.normal, rtol=0., atol=1e-12)):
            frame = p.placement
        result[p.name] = Section(frame, p.radius_m)
    result.update(getattr(part, "measurement_sites", {}))
    return result


@dataclass(frozen=True)
class Location:
    """An empty feature follows the mount. A number follows the local design path."""
    instance: str
    expected: type
    feature: str | tuple[str, ...] | float = ""
    offset: Placement = field(default_factory=Placement)
    radius_fraction: float | None = None

    def __post_init__(self):
        if (type(self.instance) is not str or not self.instance.strip()
                or not isinstance(self.expected, type) or type(self.offset) is not Placement):
            raise ValueError("Identify the instance, its design family and a rigid offset")
        if type(self.feature) is tuple:
            if not self.feature or not all(type(k) is str and k for k in self.feature):
                raise ValueError("Expected stable feature keys")
        elif type(self.feature) is not str:
            if not 0 <= real64(self.feature) <= 1:
                raise ValueError("Use a named feature or a path fraction in [0,1]")
            object.__setattr__(self, "feature", float(self.feature))
        if self.radius_fraction is not None and real64(self.radius_fraction) <= 0:
            raise ValueError("Expected a positive fraction of the local aperture")

    def renamed(self, path, name):
        return replace(self, instance=renamed_path(self.instance, path, name))

    def resolve(self, design):
        part, pose = as_assembly(design).instances[self.instance]
        if type(part) is not self.expected:
            raise ValueError("The installed design family changed")
        if type(self.feature) is not float:
            site = sites(part)[self.feature] if self.feature else Section()
        elif hasattr(part, "path_section"):
            site = part.path_section(self.feature)
        else:
            raise ValueError("This design has no specified path")
        r = site.radius_m
        if self.radius_fraction is not None:
            if r is None:
                raise ValueError("No reference radius for this feature")
            r *= self.radius_fraction
        return Section(pose.compose(site.frame).compose(self.offset), r)


def locations(design, instance="part", *, group=None):
    """A fresh selection keyed by stable names. Retain the returned bindings for exact membership."""
    part, _ = as_assembly(design).instances[instance]
    return {k: Location(instance, type(part), k) for k in sites(part)
            if group is None or type(k) is tuple and k[0] == group}


def site_changes(previous, current):
    """Compare two resolved selections by key, including changes in orientation or size."""
    added = current.keys()-previous.keys()
    removed = previous.keys()-current.keys()
    changed = {k for k in previous.keys() & current.keys() if previous[k] != current[k]}
    return added, removed, changed


@dataclass(frozen=True)
class Leg:
    """One explicitly selected span. Ordered legs may repeat or have gaps."""
    start: Location | Section
    end: Location | Section | None = None
    curve: Centerline | None = None
    initial_x: tuple[float, float, float] | None = None
    follow: bool = False

    def __post_init__(self):
        if (self.end is None) == (self.curve is None) or (self.curve is None) != (self.initial_x is None):
            raise ValueError("Specify a straight span or a local curve with its transverse axis")
        if boolean(self.follow) and (type(self.start) is not Location or type(self.end) is not Location
                            or type(self.start.feature) is not float or type(self.end.feature) is not float
                            or self.start.feature == self.end.feature
                            or replace(self.start, feature=self.end.feature) != self.end):
            raise ValueError("Follow two stations of the same installed design path")
        if self.curve is not None:
            object.__setattr__(self, "initial_x", unit_vector(self.initial_x))

    def sections(self, fractions, *, design=None):
        """Straight spans follow the chord with the projected start X axis. No implicit joins."""
        def frame(site):
            return (site if type(site) is Section else site.resolve(design)).frame
        u = array64(fractions)
        if u.ndim != 1 or not u.size or np.any((u < 0) | (u > 1)):
            raise ValueError("Specify fractions within this leg")
        if self.follow:
            a, b = self.start.feature, self.end.feature
            return tuple(replace(self.start, feature=(1-f)*a+f*b).resolve(design) for f in u)
        a = frame(self.start)
        if self.curve is not None:
            return tuple(Section(a.compose(self.curve.frame(f*self.curve.length_m, initial_x=self.initial_x)))
                         for f in u)
        delta = frame(self.end).translation_m-a.translation_m
        y = np.cross(delta, a.rotation[:, 0])
        if np.linalg.norm(y) <= 1e-12*np.linalg.norm(delta):
            raise ValueError("A distinct endpoint and a transverse starting axis are required")
        y, z = y/np.linalg.norm(y), delta/np.linalg.norm(delta)
        axes = np.column_stack((np.cross(y, z), y, z))
        return tuple(Section(Placement(axes, a.translation_m+f*delta)) for f in u)
