"""保存固定母群及实验时钟上的粒子出生状态。"""

from dataclasses import dataclass

import numpy as np

from ..physics.species import Species


def ids(values):
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise ValueError("粒子 ID 须为一维整数列")
    if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError("粒子 ID 超出 int64")
    result = array.astype(np.int64, copy=True)
    result.setflags(write=False)
    return result


def numeric(values, shape):
    result = np.array(values, dtype=np.float64, copy=True)
    if result.size == 0 and shape[0] == 0:
        result = result.reshape(shape)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"列须为有限数值且形状为 {shape}")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ParticleRelease:
    species: Species
    particle_id: np.ndarray
    weight: np.ndarray
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray

    def __post_init__(self):
        particle_id = ids(self.particle_id)
        count = len(particle_id)
        if len(np.unique(particle_id)) != count:
            raise ValueError("母粒子 ID 必须唯一")
        if not isinstance(self.species, Species):
            raise TypeError("一次释放须指定单一物种")
        object.__setattr__(self, "particle_id", particle_id)
        for column, shape in (("weight", (count,)), ("time_s", (count,)),
                              ("position_m", (count, 3)), ("velocity_m_s", (count, 3))):
            object.__setattr__(self, column, numeric(getattr(self, column), shape))
        if np.any(self.weight < 0):
            raise ValueError("权重不能为负")

    def require_same_births(self, other):
        """Check the ordered birth rows used by per-particle results."""
        if self is other:
            return
        if self.species != other.species or any(
            not np.array_equal(getattr(self, name), getattr(other, name))
            for name in ("particle_id", "weight", "time_s", "position_m", "velocity_m_s")
        ):
            raise ValueError("观测与请求的出生母群或行序不符")


def particle_release(*, species, particle_id, weight, time_s, position_m, velocity_m_s):
    return ParticleRelease(species, particle_id, weight, time_s, position_m, velocity_m_s)
