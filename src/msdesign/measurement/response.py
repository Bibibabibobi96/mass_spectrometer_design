"""Calibrations and correlated output samples. No particle, file or instrument dependencies."""

from dataclasses import dataclass, field
from itertools import product
from typing import Literal, get_args

import numpy as np

from ..physics.quantities import array64, immutable, real64, real_fields, vector


@dataclass(frozen=True)
class ResponseScope:
    """Effects are (physical instance, process) pairs, including any implicit stages."""
    start: str
    end: str
    effects: tuple[tuple[str, str], ...]
    operating_point: str
    evidence: str

    def __post_init__(self):
        effects = tuple((instance, effect) for instance, effect in self.effects)
        names = (self.start, self.end, self.operating_point, self.evidence, *sum(effects, ()))
        if (not effects or len(set(effects)) != len(effects) or self.start == self.end
                or any(type(v) is not str or not v.strip() for v in names)):
            raise ValueError("Specify response endpoints, distinct physical processes, conditions and evidence")
        object.__setattr__(self, "effects", effects)


def check_chain(*scopes):
    """Validate a proposed composition without evaluating any stages."""
    covered = set()
    for i, current in enumerate(scopes):
        if type(current) is not ResponseScope:
            raise ValueError("Only calibrated response scopes belong in a measurement chain")
        if i and scopes[i-1].end != current.start:
            raise ValueError("Response endpoints do not connect")
        if covered.intersection(current.effects):
            raise ValueError("Response process already included")
        covered.update(current.effects)


Denominator = Literal["incident", "successful", "triggered"]


@dataclass(frozen=True, eq=False)
class ResponseTable:
    """Scalar quantity on rectangular axes. One table, one denominator and one work point."""
    scope: ResponseScope
    axes: tuple[tuple[str, str, tuple[float, ...]], ...]
    quantity: str
    unit: str
    denominator: Denominator
    values: np.ndarray = field(metadata={"unit": lambda x: x.unit})
    valid: np.ndarray | None = None

    def __post_init__(self):
        axes = tuple((name, unit, tuple(map(real64, knots))) for name, unit, knots in self.axes)
        values = array64(self.values)
        if self.valid is not None:
            valid = np.asarray(self.valid)
            if valid.shape != values.shape or valid.dtype != bool or not valid.any():
                raise ValueError("Specify measured entries on the same grid")
            object.__setattr__(self, "valid", immutable(valid.view(np.uint8)).view(bool))
        if (type(self.scope) is not ResponseScope or not self.quantity.strip() or not self.unit.strip()
                or not axes or len({name for name, _, _ in axes}) != len(axes)
                or any(not name.strip() or not unit.strip() or not k or np.any(np.diff(k) <= 0)
                       for name, unit, k in axes)
                or values.shape != tuple(len(k) for _, _, k in axes)
                or self.denominator not in get_args(Denominator)):
            raise ValueError("Require a measured scalar at every specified coordinate and a denominator")
        if self.quantity == "probability" and (self.denominator != "incident" or self.unit != "1"
                or np.any((values < 0) | (values > 1))):
            raise ValueError("Absolute probability requires all incidents, including zero responses")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "values", immutable(values))

    def at(self, coordinates, *, operating_point, interpolation):
        """Coordinates keyed by (quantity, unit). No categorical interpolation or extrapolation."""
        if (operating_point != self.scope.operating_point or interpolation not in ("exact", "linear")
                or coordinates.keys() != {(k, u) for k, u, _ in self.axes}):
            raise ValueError("Check working conditions, coordinates, units and interpolation")
        corners = []
        for name, unit, knots in self.axes:
            x = real64(coordinates[name, unit])
            j = np.searchsorted(knots, x)
            if j < len(knots) and x == knots[j]:
                corners.append(((j, 1.),))
            elif j == 0 or j == len(knots) or interpolation != "linear":
                raise ValueError("Unsupported response coordinate")
            else:
                f = (x-knots[j-1])/(knots[j]-knots[j-1])
                corners.append(((j-1, 1-f), (j, f)))
        value = 0.
        for corner in product(*corners):
            key = tuple(i for i, _ in corner)
            if self.valid is not None and not self.valid[key]:
                raise ValueError("Missing response at an interpolation node")
            value += self.values[key]*np.prod([w for _, w in corner])
        return real64(value)


@dataclass(frozen=True)
class Output:
    """One output in a joint sample, relative to the parent clock and local readout frame."""
    channel: str
    delay_s: float
    charge_c: float
    position_m: tuple[float, float] | None = None

    def __post_init__(self):
        real_fields(self, "delay_s", "charge_c")
        if not self.channel.strip() or self.delay_s < 0:
            raise ValueError("Specify output channel and causal delay")
        if self.position_m is not None:
            object.__setattr__(self, "position_m", vector(self.position_m, 2))


@dataclass(frozen=True)
class JointResponse:
    """One row per observation. An empty row is an observed zero, never a missing record."""
    scope: ResponseScope
    denominator: Denominator
    rows: tuple[tuple[Output, ...], ...]

    def __post_init__(self):
        rows = tuple(map(tuple, self.rows))
        if (not rows or type(self.scope) is not ResponseScope
                or self.denominator not in get_args(Denominator)
                or any(type(v) is not Output for row in rows for v in row)
                or self.denominator == "successful" and not all(rows)):
            raise ValueError("Specify whole correlated observations and the population sampled")
        object.__setattr__(self, "rows", rows)

    @property
    def probability(self):
        if self.denominator != "incident":
            raise ValueError("Selected responses alone cannot establish absolute efficiency")
        return sum(map(bool, self.rows))/len(self.rows)
