"""Common representability limit of the two native elastic paths."""

from dataclasses import dataclass

from ..fields.gas import AxialGas
from ..physics.collisions.rates import Channel, collision_rate
from ..physics.gas import Gas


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
                or g.temperature_k <= 0 or any(s.density_m3 <= 0 for s in self.states)
                or c.process != "elastic"
                or callable(c.area_m2) or not c.area_m2 or c.cosine is not None):
            raise ValueError("Native bath requires one species, positive temperature and density and isotropic constant elastic cross section")

    def require_projectile(self, source):
        if source.species != self.channel.projectile:
            raise ValueError("Incident species differs from native population")

    def birth_rates_s_inv(self, source):
        """One local rate per release, in source order. No bound on later motion."""
        self.require_projectile(source)
        axis = "xyz".index(self.gas.axis) if isinstance(self.gas, AxialGas) else None
        for x, v in zip(source.position_m, source.velocity_m_s, strict=True):
            gas = self.gas if axis is None else self.gas.at(x[axis])
            yield collision_rate(self.channel, gas, v)
