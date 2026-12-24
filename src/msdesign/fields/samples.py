"""Field and gas observations. No evaluation, wiring or particle motion."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ..geometry.placement import xyz
from ..physics.gas import Gas
from ..physics.quantities import Channel, array64, channel_key, column64, immutable, integer, real64, vector


class FieldStatus(StrEnum):
    VALID = "valid"
    OUTSIDE = "outside"
    SOLID = "solid"
    MISSING = "missing"


@dataclass(frozen=True, eq=False)
class FieldSample:
    """A missing component is unknown. A known zero must have three explicit zeros."""

    status: FieldStatus
    electric_v_m: np.ndarray | None = None
    magnetic_t: np.ndarray | None = None
    potential_v: float | None = None

    def __post_init__(self):
        if self.potential_v is not None:
            object.__setattr__(self, "potential_v", real64(self.potential_v))
        known = self.electric_v_m is not None or self.magnetic_t is not None or self.potential_v is not None
        if type(self.status) is not FieldStatus or known != (self.status is FieldStatus.VALID):
            raise ValueError("Only valid fields can carry measured or computed components")
        for name in ("electric_v_m", "magnetic_t"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, immutable(np.asarray(vector(value, 3))))


@dataclass(frozen=True)
class GasSample:
    """Only a known empty composition or explicit zero densities denote vacuum."""

    status: FieldStatus
    gases: tuple[Gas, ...] = ()
    zone: str | None = None

    def __post_init__(self):
        if self.zone is not None and (type(self.zone) is not str or not self.zone.strip()):
            raise ValueError("Empty gas zone name")
        gases = tuple(self.gases)
        if (type(self.status) is not FieldStatus or gases and self.status is not FieldStatus.VALID
                or any(type(g) is not Gas for g in gases) or len({g.species for g in gases}) != len(gases)):
            raise ValueError("Invalid gas state or duplicate species")
        object.__setattr__(self, "gases", gases)

    @property
    def vacuum(self):
        return self.status is FieldStatus.VALID and not any(g.density_m3 for g in self.gases)


@dataclass(frozen=True, eq=False)
class Sensitivity:
    """Static dimensionless potential and/or inverse-metre vector, never a force source."""
    terminal: Channel
    problem: str
    positions_m: np.ndarray
    psi: np.ndarray | None = None
    per_m: np.ndarray | None = None

    def __post_init__(self):
        channel_key(self.terminal)
        points = array64(self.positions_m)
        if (not self.problem.strip() or points.ndim != 2 or points.shape[1] != 3
                or self.psi is None and self.per_m is None):
            raise ValueError("Identify the auxiliary problem and sampled quantities")
        object.__setattr__(self, "positions_m", immutable(points))
        if self.psi is not None:
            object.__setattr__(self, "psi", column64(self.psi, (len(points),), allow_missing=True))
        if self.per_m is not None:
            x = column64(self.per_m, points.shape, allow_missing=True)
            if np.any(np.isnan(x).any(axis=1) != np.isnan(x).all(axis=1)):
                raise ValueError("A missing vector requires three missing components")
            object.__setattr__(self, "per_m", x)


@dataclass(frozen=True, eq=False)
class Readings:
    """One SI quantity in experiment axes. A scalar clock denotes a snapshot."""
    quantity: str
    condition: str
    positions_m: np.ndarray
    time_s: float | np.ndarray
    values: np.ndarray
    status: np.ndarray | str = "valid"
    source: str = "query"
    side: str | None = None
    sample_key: tuple[str, str, int] | None = None

    def __post_init__(self):
        if self.sample_key is not None:
            trial, group, series = self.sample_key
            if not all(isinstance(s, str) and s.strip() for s in (trial, group)):
                raise ValueError("Identify the originating sample series")
            object.__setattr__(self, "sample_key", (trial, group, integer(series)))
        if self.quantity not in ("potential_v", "electric_v_m", "magnetic_t"):
            raise ValueError("Choose potential, electric field or magnetic field")
        if (self.source not in ("query", "raw", "recovered", "projected", "force_expression",
                                "integration", "measured")
                or type(self.condition) is not str or not self.condition.strip()
                or self.side is not None and (type(self.side) is not str or not self.side.strip())):
            raise ValueError("Identify the condition and extraction stage")
        p, t = xyz(self.positions_m), array64(self.time_s)
        shape = p.shape[:-1]
        status = np.asarray(self.status, dtype=str)
        if (not p.size or t.shape not in ((), shape) or status.shape not in ((), shape)
                or not np.isin(status, tuple(s.value for s in FieldStatus)).all()):
            raise ValueError("Align locations, field status and clock")
        status = np.broadcast_to(status, shape)
        scalar = self.quantity == "potential_v"
        v = array64(self.values, allow_missing=True) if scalar else xyz(self.values, allow_absent=True)
        if v.shape != (shape if scalar else p.shape) or not np.array_equal(
                np.isfinite(v if scalar else v[..., 0]), status == "valid"):
            raise ValueError("Each valid location needs one finite value, all others require NaN")
        object.__setattr__(self, "positions_m", immutable(p))
        object.__setattr__(self, "values", immutable(v))
        object.__setattr__(self, "time_s", immutable(t) if t.ndim else float(t))
        object.__setattr__(self, "status", np.frombuffer(status.tobytes(), dtype=status.dtype).reshape(shape))

    @property
    def valid(self):
        return self.status == "valid"

    def snapshot_time_s(self):
        """One experiment instant, whether recorded once or repeated at every site."""
        times = np.ravel(self.time_s)
        if np.any(times != times[0]):
            raise ValueError("A frozen field requires a common time")
        return float(times[0])
