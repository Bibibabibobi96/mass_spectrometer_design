"""以右手正交旋转及平移定义实例刚体位姿。"""

from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, immutable


@dataclass(frozen=True)
class Placement:
    rotation: np.ndarray
    translation_m: np.ndarray

    def __post_init__(self):
        rotation = array64(self.rotation)
        translation = array64(self.translation_m)
        if (rotation.shape != (3, 3) or translation.shape != (3,)
                or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-12)
                or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-12)):
            raise ValueError("位姿须由右手正交旋转和有限平移组成")
        object.__setattr__(self, "rotation", immutable(rotation))
        object.__setattr__(self, "translation_m", immutable(translation))

    def position(self, values):
        return self.velocity(values) + self.translation_m

    def velocity(self, values):
        return array64(values, allow_missing=True) @ self.rotation.T

