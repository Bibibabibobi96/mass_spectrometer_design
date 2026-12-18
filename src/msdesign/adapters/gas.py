"""Common representability limit of the two uniform native elastic paths."""

from dataclasses import dataclass

from ..physics.collisions.rates import Channel
from ..physics.gas import Gas


@dataclass(frozen=True)
class ElasticBath:
    gas: Gas
    channel: Channel

    def __post_init__(self):
        g, c = self.gas, self.channel
        if (type(g) is not Gas or type(c) is not Channel or c.target != g.species
                or min(g.density_m3, g.temperature_k) <= 0 or c.process != "elastic"
                or callable(c.area_m2) or not c.area_m2 or c.cosine is not None):
            raise ValueError("原生均匀气浴只接受单组分正温度、正密度、各向同性定截面弹性碰撞")

    def require_projectile(self, source):
        if source.species != self.channel.projectile:
            raise ValueError("碰撞入射物种与原生母群不符")
