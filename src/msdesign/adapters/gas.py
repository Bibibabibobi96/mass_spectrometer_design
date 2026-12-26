"""Common representability limit of the two native elastic paths."""

from dataclasses import dataclass

import numpy as np

from ..fields.gas import AxialGas
from ..geometry.placement import projection_roundoff
from ..physics.collisions.rates import Channel, collision_rate
from ..physics.gas import Gas


def step_edge(profile, knot, coordinates, absolute):
    """A lower-side test must exclude roundoff at an oblique interface.

    Expand the same plane error as boundary_distance_m in native length units.
    The four terms multiply |x|, |y|, |z| and |knot|, respectively.
    """
    if isinstance(profile.axis, str) or profile.interpolation != "step":
        return knot
    basis = np.vstack((np.eye(3), profile.plane_center_m(1.)))
    terms = projection_roundoff(basis, profile.normal)
    error = "+".join(f"{c:.17g}*{absolute}({v})" for c, v in zip(terms, (*coordinates, knot)) if c)
    return f"({knot}-({error}))"


@dataclass(frozen=True)
class ElasticBath:
    gas: Gas | AxialGas
    channel: Channel

    @property
    def states(self):
        return self.gas.states if type(self.gas) is AxialGas else (self.gas,)

    def __post_init__(self):
        g, c = self.states[0], self.channel
        if (type(g) is not Gas or type(c) is not Channel or c.target != g.species
                or g.temperature_k <= 0
                or c.process != "elastic"
                or callable(c.area_m2) or not c.area_m2 or c.cosine is not None):
            raise ValueError("Native bath requires one species, positive temperature and isotropic constant elastic cross section")

    def require_projectile(self, source):
        if source.species != self.channel.projectile:
            raise ValueError("Incident species differs from native population")

    def birth_rates_s_inv(self, source):
        """One local rate per release, in source order. No bound on later motion."""
        self.require_projectile(source)
        profile = self.gas.field() if isinstance(self.gas, AxialGas) else None
        for x, v in zip(source.position_m, source.velocity_m_s, strict=True):
            gas = self.gas if profile is None else profile.sample(x, 0.).gases[0]
            yield collision_rate(self.channel, gas, v)
