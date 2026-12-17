"""Named linear electric responses on installed Cartesian grids."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from math import fsum
from types import MappingProxyType

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.placement import Placement
from ..physics.quantities import array64, immutable, real64, vector
from .drive import Channel, DriveTable, StaticDrive, channel_key
from .electric import FieldSample, FieldStatus


def endpoint_weights(baseline, endpoints, voltages_v):
    """Affine coefficients for full solves, baseline first then the declared endpoint order."""
    if not endpoints or set(endpoints) != set(voltages_v):
        raise ValueError("工作电压须与端点响应轴一一对应")
    base = {k: real64(v) for k, v in baseline.items()}
    weights = []
    for axis, row in endpoints.items():
        if set(row) != set(base) or {k for k in base if real64(row[k]) != base[k]} != {axis}:
            raise ValueError("response endpoint changes the wrong electrode")
        step = real64(real64(row[axis])-base[axis])
        weights.append(real64((real64(voltages_v[axis])-base[axis])/step))
    return (real64(fsum([1., *(-w for w in weights)])), *weights)


def _stencil(axis, x):
    hi = np.searchsorted(axis, x)
    if x == axis[hi]:
        return ((hi, 1.),)
    f = (x-axis[hi-1]) / (axis[hi]-axis[hi-1])
    return ((hi-1, 1-f), (hi, f))


@dataclass(frozen=True, eq=False)
class GridDomain:
    """Local SI nodes in x,y,z order. Fixed background plus differences per volt."""

    name: str
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    fixed_v_m: np.ndarray
    per_volt: Mapping[Channel, np.ndarray]
    solids: tuple[Body, ...] = ()
    placement: Placement = field(default_factory=Placement)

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

        def snapshot(data):
            values = array64(data, allow_missing=True)
            if values.shape != shape or np.isinf(values).any():
                raise ValueError("场数据须与 xyz 网格对应，每节点三个分量，缺测用 NaN")
            return immutable(values)

        if not isinstance(self.per_volt, Mapping):
            raise ValueError("须按通道名提供每伏响应")
        responses = {channel_key(k): snapshot(v) for k, v in self.per_volt.items()}
        object.__setattr__(self, "solids", solids)
        object.__setattr__(self, "axes_m", axes)
        object.__setattr__(self, "fixed_v_m", snapshot(self.fixed_v_m))
        object.__setattr__(self, "per_volt", MappingProxyType(responses))

    def _local_sample(self, point, drives, time_s):
        if any(body.contains(point) for body in self.solids):
            return FieldSample(FieldStatus.SOLID)
        nodes = tuple(((i, j, k), x*y*z) for (i,x), (j,y), (k,z) in product(
            *(_stencil(a, p) for a, p in zip(self.axes_m, point, strict=True))))

        def interpolate(data):
            return sum(weight * data[index] for index, weight in nodes)

        terms = [interpolate(self.fixed_v_m)]
        for key, voltage in drives.voltages_v(time_s).items():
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

    def __post_init__(self):
        domains = tuple(self.domains)
        if not domains or any(type(d) is not GridDomain for d in domains):
            raise ValueError("响应基须包含独立场域")
        if len({d.name for d in domains}) != len(domains):
            raise ValueError("场域名称重复")
        if any(d.per_volt.keys() != domains[0].per_volt.keys() for d in domains[1:]):
            raise ValueError("各场域的响应通道必须一致")
        object.__setattr__(self, "domains", domains)

    def at_voltages(self, voltages_v):
        if not isinstance(voltages_v, Mapping):
            raise ValueError("须按通道名提供工作电压")
        return self.driven_by(DriveTable({k: StaticDrive(v) for k, v in voltages_v.items()}))

    def driven_by(self, drives):
        return SampledField(self, drives)


@dataclass(frozen=True)
class SampledField:
    """A working point shares the response arrays. No scan-specific full grid copy."""

    basis: ResponseBasis
    drives: DriveTable

    def __post_init__(self):
        if type(self.basis) is not ResponseBasis or type(self.drives) is not DriveTable:
            raise ValueError("场工况须指定响应基和具名驱动表")
        self.drives.require_channels(self.basis.domains[0].per_volt)

    @property
    def breaks_s(self):
        return self.drives.breaks_s

    def sample(self, position_m, time_s):
        time_s = real64(time_s)
        point = vector(position_m, 3)
        for domain in self.basis.domains:
            q = domain.placement.local_position(point)
            if all(a[0] <= x <= a[-1] for a,x in zip(domain.axes_m, q, strict=True)):
                return domain._local_sample(q, self.drives, time_s)
        return FieldSample(FieldStatus.OUTSIDE)

