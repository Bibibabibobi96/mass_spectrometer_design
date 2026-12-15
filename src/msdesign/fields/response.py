"""在同域线性响应上合成静态场，按实验时钟驱动 RF 空间响应。"""

from dataclasses import dataclass
from enum import StrEnum
from itertools import product

import numpy as np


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
        axes = tuple(np.array(axis, dtype=np.float64, copy=True) for axis in self.axes_m)
        if len(axes) != 3 or any(
            axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
            or np.any(np.diff(axis) <= 0) for axis in axes
        ):
            raise ValueError("每个场域需要三条至少有两个点的递增轴")
        fixed = np.array(self.fixed_v_m, dtype=np.float64, copy=True)
        per_volt = np.array(self.per_volt, dtype=np.float64, copy=True)
        shape = (*map(len, axes), 3)
        if fixed.shape != shape or per_volt.ndim != 5 or per_volt.shape[1:] != shape:
            raise ValueError("固定项和各响应必须在同一网格，且每节点有三个分量")
        for array in (*axes, fixed, per_volt):
            array.setflags(write=False)
        object.__setattr__(self, "axes_m", axes)
        object.__setattr__(self, "fixed_v_m", fixed)
        object.__setattr__(self, "per_volt", per_volt)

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
        voltages = np.asarray(voltages_v, dtype=np.float64)
        if voltages.shape != (len(self.domains[0].per_volt),) or not np.isfinite(voltages).all():
            raise ValueError("电压须为与响应通道数相同的有限电压向量")
        active = voltages != 0
        fields = tuple(
            domain.fixed_v_m + np.tensordot(voltages[active], domain.per_volt[active], axes=1)
            for domain in self.domains
        )
        for field in fields:
            field.setflags(write=False)
        return SampledField(self.domains, fields)

    def driven_by(self, drive):
        if len(self.domains[0].per_volt) != 1:
            raise ValueError("时变场须给定一个平衡电压通道的单位响应")
        return SampledField(self.domains, tuple(domain.fixed_v_m for domain in self.domains), drive)


@dataclass(frozen=True)
class SampledField:
    domains: tuple[GridDomain, ...]
    fields_v_m: tuple[np.ndarray, ...]
    drive: object = None

    def sample(self, position_m, time_s):
        point = np.asarray(position_m, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("场查询须使用有限三维坐标")
        for domain, field in zip(self.domains, self.fields_v_m, strict=True):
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

