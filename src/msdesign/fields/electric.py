"""Point samples and exact piecewise axial fields in SI units."""

from dataclasses import dataclass
from functools import cached_property, partial

import numpy as np

from ..geometry.shapes import ObservationPlane
from ..physics.quantities import array64, immutable, real64, vector
from .drive import PulseDrive, StaticDrive, breaks_s
from .query import Region, sample_regions
from .samples import FieldSample, FieldStatus


@dataclass(frozen=True)
class UniformField:
    """Unbounded reference in the experiment frame."""

    value: FieldSample
    breaks_s = ()

    def __post_init__(self):
        if type(self.value) is not FieldSample or self.value.status is not FieldStatus.VALID:
            raise ValueError("Specify known uniform field components")

    @cached_property
    def regions(self):
        return (Region((), self._constant, batch=self._batch),)

    def _constant(self, position_m, time_s):
        return self.value

    def _batch(self, positions, times, quantity):
        value = getattr(self.value, quantity)
        shape = times.shape if quantity == "potential_v" else positions.shape
        if value is None:
            return np.full(shape, np.nan), "missing"
        return np.broadcast_to(value, shape), "valid"

    def sample(self, position_m, time_s):
        vector(position_m, 3)
        real64(time_s)
        return self.value


def _edges(values):
    edges = array64(values)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("Axial field needs two increasing finite boundaries")
    return immutable(edges)


def _axial_value(field, zone, position_m, time_s):
    return FieldSample(FieldStatus.VALID, (0., 0., field.ez_at(zone, time_s)))


def _axial_batch(field, zone, positions, times, quantity):
    if quantity == "electric_v_m":
        values = np.zeros_like(positions)
        values[:, 2] = field.ez_at(zone, times)
        return values, "valid"


def _regions(field):
    e = field.edges_m
    # Descending priority gives a stationary point on an interface to its right.
    return tuple(Region((ObservationPlane(str(i), (0., 0., e[i]), "axial", normal=(0., 0., -1.)),
                         ObservationPlane.axial(str(i+1), e[i+1], "axial")),
                        partial(_axial_value, field, i), batch=partial(_axial_batch, field, i))
                 for i in reversed(range(len(e)-1)))


def _sample(field, position_m, time_s):
    return sample_regions(field.regions, position_m, time_s)


@dataclass(frozen=True, eq=False)
class AxialField:
    edges_m: np.ndarray
    ez_v_m: np.ndarray
    start_v: float | None = None
    breaks_s = ()
    sample = _sample
    regions = cached_property(_regions)

    def __post_init__(self):
        edges = _edges(self.edges_m)
        ez = array64(self.ez_v_m)
        if ez.shape != (len(edges)-1,):
            raise ValueError("Specify one finite field per segment")
        object.__setattr__(self, "edges_m", edges)
        object.__setattr__(self, "ez_v_m", immutable(ez))
        if self.start_v is not None:
            object.__setattr__(self, "start_v", real64(self.start_v))

    @classmethod
    def from_potentials(cls, edges_m, potentials_v):
        edges = _edges(edges_m)
        volts = vector(potentials_v, len(edges))
        return cls(edges, -np.diff(volts) / np.diff(edges), volts[0])

    @cached_property
    def _volts(self):
        return self.start_v-np.r_[0., np.cumsum(self.ez_v_m*np.diff(self.edges_m))]

    def potential_v(self, position_m, time_s):
        real64(time_s)
        if self.start_v is None:
            return None
        return _interpolate(self.edges_m, self._volts, position_m)

    def ez_at(self, zone, time_s):
        if np.isscalar(time_s):
            real64(time_s)
        else:
            array64(time_s)
        return self.ez_v_m[zone]

    def __eq__(self, other):
        return (type(other) is AxialField and self.start_v == other.start_v
                and np.array_equal(self.edges_m, other.edges_m)
                and np.array_equal(self.ez_v_m, other.ez_v_m))


def _interpolate(edges, volts, position_m):
    z = vector(position_m, 3)[2]
    if not edges[0] <= z <= edges[-1]:
        raise ValueError("Outside axial field")
    return np.interp(z, edges, volts)


@dataclass(frozen=True, eq=False)
class AxialVoltages:
    """Exact constant-field intervals, one voltage per ordered physical boundary."""

    edges_m: np.ndarray
    drives: tuple[StaticDrive | PulseDrive, ...]
    sample = _sample
    regions = cached_property(_regions)

    def __post_init__(self):
        edges = _edges(self.edges_m)
        drives = tuple(self.drives)
        if len(drives) != len(edges) or any(type(d) not in (StaticDrive, PulseDrive) for d in drives):
            raise ValueError("Specify static or rectangular drive at every axial boundary")
        object.__setattr__(self, "edges_m", edges)
        object.__setattr__(self, "drives", drives)

    @cached_property
    def breaks_s(self):
        return breaks_s(self.drives)

    def ez_at(self, zone, time_s):
        left = self.drives[zone].voltage_v(time_s)
        right = self.drives[zone+1].voltage_v(time_s)
        return (left-right) / (self.edges_m[zone+1]-self.edges_m[zone])

    def potential_v(self, position_m, time_s):
        t = real64(time_s)
        return _interpolate(self.edges_m, [d.voltage_v(t) for d in self.drives], position_m)

    def __eq__(self, other):
        return (type(other) is AxialVoltages and np.array_equal(self.edges_m, other.edges_m)
                and self.drives == other.drives)
