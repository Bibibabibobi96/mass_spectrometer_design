"""Reciprocal electrostatic problems on installed conductor groups, independent of motion."""

from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
from math import fsum

import numpy as np

from ..geometry.electrodes import grid_members, members, potential_groups
from ..physics.quantities import Channel, array64, channel_key, real64
from ..physics.signals import Sensitivity
from .drive import StaticDrive
from .wiring import DriveTable
from .query import measure


@dataclass(frozen=True)
class Weighting:
    """One unit terminal, connected group or linear combination at fixed reference.

    problem identifies the confirmed geometry, medium, boundary and resolution.
    Every grounded group is explicit. A signed difference is not a physical bias.
    """
    terminal: Channel
    problem: str
    voltages_v: Mapping[Channel, float]

    def __post_init__(self):
        channel_key(self.terminal)
        v = {channel_key(k): real64(x) for k, x in self.voltages_v.items()}
        if not self.problem.strip() or not any(v.values()):
            raise ValueError("Require an identified auxiliary problem and nonzero excitation")
        object.__setattr__(self, "voltages_v", MappingProxyType(v))

    @classmethod
    def installed(cls, geometry, terminal, *, problem, gains=None, ideal_grids=()):
        conductors = members(geometry)
        if any(len(e.terminals) != 1 for _, e in conductors):
            raise ValueError("A prescribed wall profile does not define a conducting pickup")
        groups = potential_groups(conductors, grid_members(ideal_grids))
        gains = {terminal: 1.} if gains is None else gains
        if not gains.keys() <= set(groups):
            raise ValueError("Unknown measurement conductor")
        return cls(terminal, problem, {k: gains.get(k, 0.) for k in groups})

    def excitation(self):
        return DriveTable({k: StaticDrive(v) for k, v in self.voltages_v.items()})

    def combine(self, *terms):
        """Each term gives coefficient, problem, actual boundary volts and (xyz, V, E).

        Coefficients are explicit. Include the negative baseline term for biased
        endpoint solves. Check the complete voltage pattern before combining samples.
        """
        if not terms:
            raise ValueError("Supply a direct solution or explicit independent responses")
        points = None
        phi = field = None
        weights = []
        for coefficient, problem, volts, (xyz, v, e) in terms:
            if problem != self.problem or volts.keys() != self.voltages_v.keys():
                raise ValueError("Incompatible problem or incomplete boundary")
            a = real64(coefficient)
            weights.append({k: a*real64(x) for k, x in volts.items()})
            p = array64(xyz)
            if points is None:
                points = p
            elif not np.array_equal(p, points):
                raise ValueError("Responses require identical locations")
            if v is not None:
                y = array64(v, allow_missing=True)
                if y.shape != (len(p),):
                    raise ValueError("One potential per point")
                phi = a*y if phi is None else phi+a*y
            if e is not None:
                x = array64(e, allow_missing=True)
                if x.shape != p.shape:
                    raise ValueError("One field vector per point")
                field = a*x if field is None else field+a*x
        for k, target in self.voltages_v.items():
            actual = fsum(row[k] for row in weights)
            if abs(actual-target) > 8*abs(np.spacing(target)):
                raise ValueError("Available excitations cannot reproduce the requested terminal")
        if any((v is None) != (phi is None) or (e is None) != (field is None)
               for _, _, _, (_, v, e) in terms):
            raise ValueError("Use the same quantities on every response")
        return Sensitivity(self.terminal, self.problem, points, phi, field)

    def from_basis(self, basis, points_m, *, inputs_v=None, accuracy=None):
        """Subtract the same zero-input background at identical points across all levels."""
        basis.require_reuse(self.problem, accuracy=accuracy)
        inputs = self.voltages_v if inputs_v is None else inputs_v
        terms = []
        for factor, values in ((1., inputs), (-1., dict.fromkeys(inputs, 0.))):
            response = basis.at_voltages(values)
            field = measure(response, points_m, 0., quantity="electric_v_m", condition=self.problem)
            terms.append((factor, self.problem, response.drives.voltages_v(0.), (points_m, None, field.values)))
        return self.combine(*terms)
