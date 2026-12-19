"""Prescribed collision inputs and retained facts. No integration or source sampling."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass

import numpy as np

from ..fields.query import GasProvider, regions_of
from ..particles.events import EVENT_STREAM
from ..particles.provenance import Production
from ..particles.release import ParticleRelease, id64, ids
from ..physics.collisions.rates import Channel
from ..physics.collisions.scattering import Scattering
from ..physics.quantities import boolean


@dataclass(frozen=True)
class Collisions:
    gas: GasProvider
    channels: tuple[Channel, ...]
    _: KW_ONLY
    seed: int
    sample_group: str
    record: bool | frozenset[int] = False

    def __post_init__(self):
        regions_of(self.gas)
        channels = tuple(self.channels)
        if not channels or any(type(c) is not Channel for c in channels):
            raise ValueError("须明确指定分项碰撞模型")
        if (len({c.model for c in channels}) != len(channels)
                or len({(c.projectile, c.target, c.process, c.threshold_j) for c in channels}) != len(channels)):
            raise ValueError("模型名或碰撞通道重复")
        if not isinstance(self.sample_group, str) or not self.sample_group.strip():
            raise ValueError("碰撞随机样本组不能为空")
        object.__setattr__(self, "seed", id64(self.seed))
        object.__setattr__(self, "channels", tuple(sorted(channels, key=lambda c: c.model)))
        keep = self.record
        if isinstance(keep, frozenset):
            keep = frozenset(map(int, ids(keep)))
        else:
            keep = boolean(keep)
        object.__setattr__(self, "record", keep)

    @property
    def random_stream(self):
        return EVENT_STREAM, self.sample_group, str(self.seed)

    def for_species(self, species):
        selected = tuple(c for c in self.channels if c.projectile == species)
        if not selected:
            raise ValueError(f"未指定物种 {species.kind} 的碰撞模型")
        return selected


@dataclass(frozen=True)
class Collision:
    particle_id: int
    number: int
    model: str
    zone: str | None
    time_s: float
    position_m: tuple
    incoming_m_s: tuple
    target_m_s: tuple
    result: Scattering


@dataclass(frozen=True)
class CollisionHistory:
    source: ParticleRelease
    counts: Mapping[tuple[int, str, str | None], int]
    events: tuple[Collision, ...] | None
    products: tuple[ParticleRelease, ...]
    production: tuple[Production, ...]
    # One unfinished exponential clock per active row at an intentional cutoff.
    pending: Mapping[int, tuple[int, float]]
    conditions: Collisions

    def require_replay(self, stream, ends):
        """A replay starts at birth. A matching total cannot prove which particle collided."""
        if (self.conditions.random_stream != stream or self.conditions.record is not True
                or self.events is None or ends is None):
            raise ValueError("逐事件重放须有对应的随机依据、完整碰撞记录和终态")
        previous = {}
        counts = Counter()
        models = {c.model for c in self.conditions.for_species(self.source.species)}
        rows = self.source.rows_for((e.particle_id for e in self.events), coverage="events")
        for event, row in zip(self.events, rows, strict=True):
            pid = event.particle_id
            if event.model not in models:
                raise ValueError("碰撞粒子或模型与本次追踪不符")
            birth, stop = self.source.time_s[row], ends[row].stop_s
            number, time = previous.get(pid, (0, birth))
            if event.number != number+1 or not time <= event.time_s or stop is None or event.time_s > stop:
                raise ValueError("碰撞序号或实验时刻与本次追踪不符")
            previous[pid] = event.number, event.time_s
            counts[pid, event.model, event.zone] += 1
        if dict(counts) != self.counts:
            raise ValueError("逐粒子、模型、气区的碰撞计数不符")

    def require_prefix(self, other, before_s, check):
        """Compare realized interactions only through the uncontrolled part of both flights."""
        self.source.require_same_births(other.source)
        if self.conditions.record is not True or self.events is None or other.events is None:
            raise ValueError("比较共同历程需要完整的实际碰撞记录")
        if self.conditions != other.conditions:
            raise ValueError("共同历程的气体、模型或随机输入不同")
        left, right = ([e for e in h.events if e.time_s < before_s] for h in (self, other))
        if len(left) != len(right):
            raise ValueError("控制前碰撞次数不同")

        def signature(e):
            return e.particle_id, e.number, e.model, e.zone, tuple(s for s, _ in e.result.products)

        def velocities(e):
            rows = e.incoming_m_s, e.target_m_s, e.result.primary_m_s, e.result.neutral_m_s
            return [x for x in rows if x is not None]+[v for _, v in e.result.products]

        for a, b in zip(left, right, strict=True):
            if (signature(a) != signature(b) or abs(a.time_s-b.time_s) > check.time_atol_s
                    or not np.allclose(a.position_m, b.position_m, rtol=0, atol=check.position_atol_m)
                    or not np.allclose(velocities(a), velocities(b), rtol=0, atol=check.velocity_atol_m_s)):
                raise ValueError(f"控制前碰撞历程不同，粒子 {a.particle_id} 事件 {a.number}")
