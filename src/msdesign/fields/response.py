"""Named linear electric responses on installed Cartesian grids."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property, partial
from itertools import product
from math import fsum
from types import MappingProxyType

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.placement import Placement
from ..geometry.shapes import ObservationPlane, box_faces
from ..physics.quantities import array64, immutable, real64
from .drive import StaticDrive
from .wiring import Channel, Connection, DriveTable, channel_key
from .query import FieldSample, FieldStatus, Region, sample_regions


def _steps(baseline, endpoints):
    base = {k: real64(v) for k, v in baseline.items()}
    for axis, row in endpoints.items():
        if set(row) != set(base) or {k for k in base if real64(row[k]) != base[k]} != {axis}:
            raise ValueError("response endpoint changes the wrong electrode")
        yield axis, real64(real64(row[axis])-base[axis])


def endpoint_weights(baseline, endpoints, voltages_v):
    """Affine coefficients for full solves, baseline first then the declared endpoint order."""
    if not endpoints or set(endpoints) != set(voltages_v):
        raise ValueError("工作电压须与端点响应轴一一对应")
    weights = [real64((real64(voltages_v[k])-real64(baseline[k]))/step)
               for k, step in _steps(baseline, endpoints)]
    return (real64(fsum([1., *(-w for w in weights)])), *weights)


def _stencil(axis, x):
    hi = np.searchsorted(axis, x)
    if x == axis[hi]:
        return ((hi, 1.),)
    f = (x-axis[hi-1]) / (axis[hi]-axis[hi-1])
    return ((hi-1, 1-f), (hi, f))


@dataclass(frozen=True, eq=False)
class GridDomain:
    """Local SI nodes in x,y,z order. One reference field plus differences per volt."""

    name: str
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    fixed_v_m: np.ndarray
    per_volt: Mapping[Channel, np.ndarray]
    solids: tuple[Body, ...] = ()
    placement: Placement = field(default_factory=Placement)
    reference_v: Mapping[Channel, float] | None = None
    _cuts: tuple[ObservationPlane, ...] = field(init=False, repr=False)

    @classmethod
    def from_endpoints(cls, name, axes_m, *, baseline_v, baseline_v_m, endpoints_v, endpoints_v_m,
                       solids=(), placement=Placement()):
        """One shared boundary problem and grid. Convert full solves to differences once."""
        if not endpoints_v or set(endpoints_v) != set(endpoints_v_m):
            raise ValueError("端点解须与电压轴一一对应")
        base = array64(baseline_v_m, allow_missing=True)
        increments = {}
        for key, step in _steps(baseline_v, endpoints_v):
            value = array64(endpoints_v_m[key], allow_missing=True)
            if value.shape != base.shape or np.isinf(value).any():
                raise ValueError("完整端点解须与基线共用同一网格")
            increments[key] = (value-base)/step
        reference = {key: baseline_v[key] for key in increments}
        return cls(name, axes_m, base, increments, solids, placement, reference)

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip() or type(self.placement) is not Placement:
            raise ValueError("场域须有非空名称和明确的刚体位姿")
        solids = tuple(self.solids)
        if any(type(s) is not Body for s in solids):
            raise ValueError("场域只接收局部实体，不能回调设计")
        for solid in solids:
            solid.contains((0., 0., 0.))  # Reject unsupported point queries before tracking.
        axes = tuple(immutable(array64(axis)) for axis in self.axes_m)
        if len(axes) != 3 or any(a.ndim != 1 or len(a) < 2 or np.any(np.diff(a) <= 0) for a in axes):
            raise ValueError("每个场域需要三条至少有两个点的递增轴")
        shape = (*map(len, axes), 3)
        cuts = set()

        def snapshot(data):
            values = array64(data, allow_missing=True)
            if values.shape != shape or np.isinf(values).any():
                raise ValueError("场数据须与 xyz 网格对应，每节点三个分量，缺测用 NaN")
            # A thin invalid stencil can fit entirely between two RK stages.
            if np.isnan(values).any():
                missing = np.isnan(values).any(axis=-1)
                for i, axis in enumerate(axes):
                    change = np.diff(np.moveaxis(missing, i, 0), axis=0).any(axis=(1, 2))
                    cuts.update((i, j+1) for j in np.flatnonzero(change[:-1] | change[1:]))
            return immutable(values)

        if not isinstance(self.per_volt, Mapping):
            raise ValueError("须按通道名提供每伏响应")
        responses = {channel_key(k): snapshot(v) for k, v in self.per_volt.items()}
        reference = self.reference_v if self.reference_v is not None else dict.fromkeys(responses, 0.)
        if not isinstance(reference, Mapping) or reference.keys() != responses.keys():
            raise ValueError("基准电压须与每伏响应一一对应")
        object.__setattr__(self, "reference_v", MappingProxyType({k: real64(v) for k, v in reference.items()}))
        object.__setattr__(self, "solids", solids)
        object.__setattr__(self, "axes_m", axes)
        object.__setattr__(self, "fixed_v_m", snapshot(self.fixed_v_m))
        object.__setattr__(self, "per_volt", MappingProxyType(responses))
        planes = []
        for i, j in sorted(cuts):
            point = np.zeros(3)
            point[i] = axes[i][j]
            face = ObservationPlane(f"axis{i}-{j}", point, normal=np.eye(3)[i])
            planes.append(face.placed(self.placement, instance=self.name))
        object.__setattr__(self, "_cuts", tuple(planes))

    def _sample(self, position_m, time_s, *, drives):
        point = self.placement.local_position(position_m)
        for i, (axis, x) in enumerate(zip(self.axes_m, point, strict=True)):
            if axis[0] <= x <= axis[-1]:
                continue
            # A projected face can round to the other side on inverse rotation.
            # Only evaluate the actual end node, never an extrapolated stencil.
            bound = axis[0] if x < axis[0] else axis[-1]
            scale = np.linalg.norm(position_m) + np.linalg.norm(self.placement.translation_m)
            if abs(x-bound) > 8*np.finfo(float).eps*scale:
                return FieldSample(FieldStatus.OUTSIDE)
            point[i] = bound
        if any(body.contains(point) for body in self.solids):
            return FieldSample(FieldStatus.SOLID)
        nodes = tuple(((i, j, k), x*y*z) for (i,x), (j,y), (k,z) in product(
            *(_stencil(a, p) for a, p in zip(self.axes_m, point, strict=True))))

        def interpolate(data):
            return sum(weight * data[index] for index, weight in nodes)

        terms = [interpolate(self.fixed_v_m)]
        for key, voltage in drives.voltages_v(time_s).items():
            voltage -= self.reference_v[key]
            if voltage:
                terms.append(voltage * interpolate(self.per_volt[key]))
        # Near a field null the residual must not depend on channel insertion order.
        result = tuple(map(fsum, zip(*terms, strict=True)))
        if np.isnan(result).any():
            return FieldSample(FieldStatus.MISSING)
        return FieldSample(FieldStatus.VALID, self.placement.vector(result))


@dataclass(frozen=True)
class ResponseBasis:
    """Domains override in declared order. Each uses the same named physical channels."""

    domains: tuple[GridDomain, ...]
    wiring: Mapping[Channel, Connection] | None = None

    def __post_init__(self):
        domains = tuple(self.domains)
        if not domains or any(type(d) is not GridDomain for d in domains):
            raise ValueError("响应基须包含独立场域")
        if len({d.name for d in domains}) != len(domains):
            raise ValueError("场域名称重复")
        if any(d.per_volt.keys() != domains[0].per_volt.keys() for d in domains[1:]):
            raise ValueError("各场域的响应通道必须一致")
        object.__setattr__(self, "domains", domains)
        if self.wiring is not None:
            zero = dict.fromkeys(domains[0].per_volt, StaticDrive(0))
            object.__setattr__(self, "wiring", DriveTable(zero, self.wiring).wiring)

    def at_voltages(self, voltages_v):
        if not isinstance(voltages_v, Mapping):
            raise ValueError("须按通道名提供工作电压")
        return self.driven_by(DriveTable({k: StaticDrive(v) for k, v in voltages_v.items()}, self.wiring))

    def driven_by(self, drives):
        return SampledField(self, drives)


@dataclass(frozen=True)
class SampledField:
    """A working point shares the response arrays. No scan-specific full grid copy."""

    basis: ResponseBasis
    drives: DriveTable
    _coefficients: DriveTable = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.basis) is not ResponseBasis or type(self.drives) is not DriveTable:
            raise ValueError("场工况须指定响应基和具名驱动表")
        coefficients = self.drives
        if self.basis.wiring is not None:
            if self.drives.wiring != self.basis.wiring:
                raise ValueError("独立模式响应的接线或共同偏置已改变")
            # The spatial increments already contain the signed electrode gains.
            coefficients = DriveTable(self.drives.channels)
        coefficients.require_channels(self.basis.domains[0].per_volt)
        object.__setattr__(self, "_coefficients", coefficients)

    @property
    def breaks_s(self):
        return self.drives.breaks_s

    @cached_property
    def regions(self):
        return tuple(Region(tuple(box_faces(d.axes_m, d.placement, d.name)),
                            partial(d._sample, drives=self._coefficients),
                            tuple(s.placed(d.placement) for s in d.solids), d._cuts) for d in self.basis.domains)

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)

