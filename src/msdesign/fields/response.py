"""在同域线性响应上合成静态场，按实验时钟驱动 RF 空间响应。"""

from dataclasses import dataclass, field
from enum import StrEnum
from itertools import product

import numpy as np

from ..physics.quantities import array64, immutable, real64, vector
from .drive import PulseDrive, RFDrive, StaticDrive


class FieldStatus(StrEnum):
    VALID = "valid"
    OUTSIDE = "outside"
    SOLID = "solid"
    MISSING = "missing"


@dataclass(frozen=True)
class ElectricSample:
    status: FieldStatus
    electric_v_m: np.ndarray | None = None


@dataclass(frozen=True)
class GridDomain:
    """同一网格上的固定项及按通道排列的单位电压响应。"""

    name: str
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    fixed_v_m: np.ndarray
    per_volt: np.ndarray
    solid: object = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("场域名称须为非空字符串")
        if self.solid is not None and not callable(self.solid):
            raise ValueError("须提供实体判定函数")
        axes = tuple(immutable(array64(axis)) for axis in self.axes_m)
        if len(axes) != 3 or any(
            axis.ndim != 1 or len(axis) < 2
            or np.any(np.diff(axis) <= 0) for axis in axes
        ):
            raise ValueError("每个场域需要三条至少有两个点的递增轴")
        fixed = array64(self.fixed_v_m, allow_missing=True)
        per_volt = array64(self.per_volt, allow_missing=True)
        shape = (*map(len, axes), 3)
        if fixed.shape != shape or per_volt.ndim != 5 or per_volt.shape[1:] != shape:
            raise ValueError("固定项和各响应必须在同一网格，且每节点有三个分量")
        object.__setattr__(self, "axes_m", axes)
        object.__setattr__(self, "fixed_v_m", immutable(fixed))
        object.__setattr__(self, "per_volt", immutable(per_volt))

    def contains(self, point):
        return all(axis[0] <= coordinate <= axis[-1]
                   for axis, coordinate in zip(self.axes_m, point, strict=True))

    def interpolate(self, array, point):
        stencil = []
        for axis, coordinate in zip(self.axes_m, point, strict=True):
            high = int(np.searchsorted(axis, coordinate))
            if coordinate == axis[high]:
                stencil.append(((high, 1.0),))
            else:
                fraction = (coordinate - axis[high - 1]) / (axis[high] - axis[high - 1])
                stencil.append(((high - 1, 1.0 - fraction), (high, fraction)))
        result = np.zeros(3)
        for ((i, x), (j, y), (k, z)) in product(*stencil):
            result += x * y * z * array[i, j, k]
        return result


@dataclass(frozen=True)
class ResponseBasis:
    """按给定覆盖顺序使用第一个空间域，其实体和缺数据状态也保留。"""

    domains: tuple[GridDomain, ...]

    def __post_init__(self):
        domains = tuple(self.domains)
        if not domains or len({domain.name for domain in domains}) != len(domains):
            raise ValueError("响应基须包含一个或多个唯一命名的域")
        if len({len(domain.per_volt) for domain in domains}) != 1:
            raise ValueError("所有域必须使用同一电压通道数")
        object.__setattr__(self, "domains", domains)

    def at_voltages(self, voltages_v):
        return SampledField(self, voltages_v=voltages_v)

    def driven_by(self, drive):
        return SampledField(self, drive=drive)


@dataclass(frozen=True)
class SampledField:
    """Fixed voltages or one drive on the named domains of a single response basis."""

    basis: ResponseBasis
    voltages_v: tuple[float, ...] | None = None
    drive: StaticDrive | RFDrive | PulseDrive | None = None
    fields_v_m: tuple[np.ndarray, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        count = len(self.basis.domains[0].per_volt)
        if (self.drive is None) == (self.voltages_v is None):
            raise ValueError("须指定固定电压向量或一路驱动")
        if self.drive is not None:
            if count != 1 or not isinstance(self.drive, (StaticDrive, RFDrive, PulseDrive)):
                raise ValueError("时变场须给定一路驱动和对应的单通道单位响应")
        else:
            object.__setattr__(self, "voltages_v", vector(self.voltages_v, count))
        # Never combine an inactive response with missing nodes into the result.
        active = [(i, v) for i, v in enumerate(self.voltages_v or ()) if v != 0]
        fields = []
        for domain in self.basis.domains:
            if not active:
                fields.append(domain.fixed_v_m)
                continue
            combined = domain.fixed_v_m.copy()
            for index, voltage in active:
                combined += voltage * domain.per_volt[index]
            fields.append(immutable(combined))
        object.__setattr__(self, "fields_v_m", tuple(fields))

    def sample(self, position_m, time_s):
        time_s = real64(time_s)
        point = array64(position_m)
        if point.shape != (3,):
            raise ValueError("场查询须使用有限三维坐标")
        for domain, field in zip(self.basis.domains, self.fields_v_m, strict=True):
            if domain.contains(point):
                if domain.solid is not None and domain.solid(point):
                    return ElectricSample(FieldStatus.SOLID)
                result = domain.interpolate(field, point)
                if self.drive is not None:
                    voltage = self.drive.voltage_v(time_s)
                    if voltage != 0:
                        result += voltage * domain.interpolate(domain.per_volt[0], point)
                if not np.isfinite(result).all():
                    return ElectricSample(FieldStatus.MISSING)
                return ElectricSample(FieldStatus.VALID, result)
        return ElectricSample(FieldStatus.OUTSIDE)

