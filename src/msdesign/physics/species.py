"""SI physical constants fixed to CODATA 2018."""

from dataclasses import dataclass

from .quantities import integer, real64

ELEMENTARY_CHARGE_C = 1.602176634e-19
ATOMIC_MASS_KG = 1.66053906660e-27
AVOGADRO_MOL_INV = 6.02214076e23
ELECTRON_MASS_KG = 9.1093837015e-31


@dataclass(frozen=True)
class Species:
    kind: str
    mass_kg: float
    charge_c: float

    def __post_init__(self):
        if type(self.kind) is not str or not self.kind.strip():
            raise ValueError("Empty species kind")
        object.__setattr__(self, "mass_kg", real64(self.mass_kg))
        object.__setattr__(self, "charge_c", real64(self.charge_c))
        if self.mass_kg <= 0:
            raise ValueError("Expected finite positive mass and finite charge")

    @property
    def charge_to_mass_c_kg(self) -> float:
        return self.charge_c / self.mass_kg


def ion(mass_u: float, charge_state: int) -> Species:
    charge_state = integer(charge_state)
    if charge_state == 0:
        raise ValueError("Ion charge state must be nonzero integer")
    return Species("ion", real64(mass_u) * ATOMIC_MASS_KG, charge_state * ELEMENTARY_CHARGE_C)


def electron() -> Species:
    return Species("electron", ELECTRON_MASS_KG, -ELEMENTARY_CHARGE_C)
