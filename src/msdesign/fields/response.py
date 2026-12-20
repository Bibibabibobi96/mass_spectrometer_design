"""Named linear electric responses on installed Cartesian grids."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property, partial
from math import fsum
from types import MappingProxyType

import numpy as np

from ..geometry.electrodes import Body
from ..geometry.extent import Extent
from ..geometry.placement import Placement
from ..geometry.shapes import ObservationPlane, box_faces
from ..physics.quantities import array64, immutable, real64
from .drive import StaticDrive
from .coverage import Coverage
from .grid import missing_cuts, nodes_at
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


@dataclass(frozen=True, eq=False)
class GridDomain:
    """Local SI nodes in x,y,z order. Static vector map or electric response basis."""

    name: str
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    fixed_v_m: np.ndarray | None = None
    per_volt: Mapping[Channel, np.ndarray] = field(default_factory=dict)
    solids: tuple[Body, ...] = ()
    placement: Placement = field(default_factory=Placement)
    reference_v: Mapping[Channel, float] | None = None
    magnetic_t: np.ndarray | None = None
    problem: str | None = None
    breaks_s = ()
    _cuts: tuple[ObservationPlane, ...] = field(init=False, repr=False)

    @classmethod
    def from_samples(cls, name, axes_m, points_m, *, electric_v_m=None, magnetic_t=None,
                     solids=(), placement=Placement(), problem=None):
        """One static Cartesian snapshot, local SI coordinates, last axis varies fastest."""
        axes = tuple(array64(a) for a in axes_m)
        if len(axes) != 3 or any(a.ndim != 1 for a in axes) or (electric_v_m is None) == (magnetic_t is None):
            raise ValueError("须指定三条坐标轴和一种静态矢量场")
        shape = tuple(map(len, axes))
        p = array64(points_m)
        values = array64(electric_v_m if magnetic_t is None else magnetic_t, allow_missing=True)
        if p.shape != (np.prod(shape), 3) or values.shape != p.shape:
            raise ValueError("场点和场值须逐行对应完整网格")
        xyz = p.reshape(*shape, 3)
        for i, a in enumerate(axes):
            expected = a.reshape(tuple(-1 if j == i else 1 for j in range(3)))
            if not np.allclose(xyz[..., i], expected, rtol=8*np.finfo(float).eps, atol=0.):
                raise ValueError("场点与声明的 xyz 坐标或顺序不符")
        grid = values.reshape(*shape, 3)
        return cls(name, axes, fixed_v_m=grid if magnetic_t is None else None,
                   magnetic_t=grid if magnetic_t is not None else None,
                   solids=solids, placement=placement, problem=problem)

    @classmethod
    def from_endpoints(cls, name, axes_m, *, baseline_v, baseline_v_m, endpoints_v, endpoints_v_m,
                       solids=(), placement=Placement(), problem=None):
        """One shared boundary problem and grid. Convert full solves to differences once."""
        if not endpoints_v or set(endpoints_v) != set(endpoints_v_m):
            raise ValueError("端点解须与电压轴一一对应")
        base = array64(baseline_v_m, allow_missing=True)
        increments = {}
        for key, step in _steps(baseline_v, endpoints_v):
            value = array64(endpoints_v_m[key], allow_missing=True)
            if value.shape != base.shape:
                raise ValueError("完整端点解须与基线共用同一网格")
            increments[key] = (value-base)/step
        reference = {key: baseline_v[key] for key in increments}
        return cls(name, axes_m, base, increments, solids, placement, reference, problem=problem)

    def __post_init__(self):
        if self.problem is not None and (type(self.problem) is not str or not self.problem.strip()):
            raise ValueError("共同物理问题需有确定版本")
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
            if values.shape != shape:
                raise ValueError("场数据须与 xyz 网格对应，每节点三个分量，缺测用 NaN")
            # A thin invalid stencil can fit entirely between two RK stages.
            if np.isnan(values).any():
                missing = np.isnan(values).any(axis=-1)
                cuts.update(missing_cuts(missing))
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
        if self.magnetic_t is not None:
            if self.fixed_v_m is not None or responses:
                raise ValueError("电场与磁场图独立指定覆盖和缺测")
            object.__setattr__(self, "magnetic_t", snapshot(self.magnetic_t))
        elif self.fixed_v_m is not None:
            object.__setattr__(self, "fixed_v_m", snapshot(self.fixed_v_m))
        else:
            raise ValueError("场图须指定电场或磁场，未知不能补零")
        object.__setattr__(self, "per_volt", MappingProxyType(responses))
        planes = []
        for i, j in sorted(cuts):
            point = np.zeros(3)
            point[i] = axes[i][j]
            face = ObservationPlane(f"axis{i}-{j}", point, normal=np.eye(3)[i])
            planes.append(face.placed(self.placement, instance=self.name))
        object.__setattr__(self, "_cuts", tuple(planes))

    def _region(self, drives=None, active=None):
        if drives is None and self.per_volt:
            raise ValueError("电压响应须先绑定全部驱动")
        faces = (box_faces(self.axes_m, self.placement, self.name) if active is None else
                 box_faces(tuple(zip(active.low_m, active.high_m)), Placement(), self.name))
        return Region(tuple(faces),
                      partial(self._sample, drives=drives),
                      tuple(s.placed(self.placement) for s in self.solids), self._cuts)

    @cached_property
    def regions(self):
        return (self._region(),)

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)

    def _sample(self, position_m, time_s, *, drives):
        point = self.placement.local_position(position_m)
        scale = np.linalg.norm(position_m) + np.linalg.norm(self.placement.translation_m)
        nodes = nodes_at(self.axes_m, point, scale)
        if not nodes:
            return FieldSample(FieldStatus.OUTSIDE)

        def interpolate(data):
            return sum(weight * data[index] for index, weight in nodes)

        magnetic = self.magnetic_t is not None
        terms = [interpolate(self.magnetic_t if magnetic else self.fixed_v_m)]
        for key, voltage in (drives.voltages_v(time_s).items() if drives else ()):
            voltage -= self.reference_v[key]
            if voltage:
                terms.append(voltage * interpolate(self.per_volt[key]))
        # Near a field null the residual must not depend on channel insertion order.
        result = tuple(map(fsum, zip(*terms, strict=True)))
        if np.isnan(result).any():
            return FieldSample(FieldStatus.MISSING)
        lab = self.placement.vector(result)
        if magnetic:
            return FieldSample(FieldStatus.VALID, magnetic_t=lab)
        return FieldSample(FieldStatus.VALID, electric_v_m=lab)


@dataclass(frozen=True)
class ResponseBasis:
    """Multiple grids require an explicit, independently checked joint coverage."""

    domains: tuple[GridDomain, ...]
    wiring: Mapping[Channel, Connection] | None = None
    coverage: Coverage | None = None

    def __post_init__(self):
        domains = tuple(self.domains)
        if not domains or any(type(d) is not GridDomain or d.fixed_v_m is None for d in domains):
            raise ValueError("响应基须包含独立场域")
        if len({d.name for d in domains}) != len(domains):
            raise ValueError("场域名称重复")
        if any(d.per_volt.keys() != domains[0].per_volt.keys() for d in domains[1:]):
            raise ValueError("各场域的响应通道必须一致")
        if self.coverage is None:
            if len(domains) != 1:
                raise ValueError("多个响应网格须指定共同问题及可信覆盖")
        else:
            by_name = {d.name: d for d in domains}
            if by_name.keys() != {w.source for w in self.coverage.windows}:
                raise ValueError("取场区与网格不对应")
            domains = tuple(by_name[w.source] for w in self.coverage.windows)
            for d, w in zip(domains, self.coverage.windows):
                if d.problem != w.problem:
                    raise ValueError("场图自身的共同物理问题版本缺失或不符")
                limits = Extent(*(tuple(axis[i] for axis in d.axes_m) for i in (0, -1)))
                h = np.array([np.max(np.diff(axis)) for axis in d.axes_m])
                rotation = np.abs(d.placement.rotation)
                step = rotation @ h if np.all((rotation == 0) | (rotation == 1)) else np.full(3, max(h))
                if (not all(limits.contains(p) for p in d.placement.local_position(w.computed.corners_m))
                        or np.any(step > np.add(w.spacing_m, 4*np.spacing(step)))):
                    raise ValueError("计算范围或声明的分辨率与实际网格不符")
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
        if self.basis.coverage is None:
            return (self.basis.domains[0]._region(self._coefficients),)
        return tuple(d._region(self._coefficients, w.active)
                     for d, w in zip(self.basis.domains, self.basis.coverage.windows))

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)

