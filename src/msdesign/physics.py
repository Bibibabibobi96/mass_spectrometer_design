"""以 CODATA 2018 的固定值定义统一的 SI 物性常量。"""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

ELEMENTARY_CHARGE_C = 1.602176634e-19
ATOMIC_MASS_KG = 1.66053906660e-27
ELECTRON_MASS_KG = 9.1093837015e-31


@dataclass(frozen=True)
class Species:
    kind: str
    mass_kg: float
    charge_c: float

    def __post_init__(self):
        if not isfinite(self.mass_kg) or self.mass_kg <= 0 or not isfinite(self.charge_c):
            raise ValueError("质量须为有限正值，电荷须为有限值")

    @property
    def charge_to_mass_c_kg(self) -> float:
        return self.charge_c / self.mass_kg


def ion(mass_u: float, charge_state: int) -> Species:
    if isinstance(charge_state, bool) or not isinstance(charge_state, Integral) or charge_state == 0:
        raise ValueError("离子电荷态须为非零整数")
    return Species("ion", mass_u * ATOMIC_MASS_KG, charge_state * ELEMENTARY_CHARGE_C)


def electron() -> Species:
    return Species("electron", ELECTRON_MASS_KG, -ELEMENTARY_CHARGE_C)

