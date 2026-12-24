"""Prescribed collision inputs and retained facts. No integration or source sampling."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass

import numpy as np

from ..fields.query import GasProvider, regions_of
from ..particles.events import EVENT_STREAM
from ..particles.provenance import Production
from ..particles.release import ParticleRelease
from ..physics.collisions.rates import Channel
from ..physics.collisions.scattering import Scattering
from ..physics.quantities import boolean, int64, integers64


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
            raise ValueError("Specify individual collision models")
        if (len({c.model for c in channels}) != len(channels)
                or len({(c.projectile, c.target, c.process, c.threshold_j) for c in channels}) != len(channels)):
            raise ValueError("Duplicate model name or collision channel")
        if not isinstance(self.sample_group, str) or not self.sample_group.strip():
            raise ValueError("Empty collision sample group")
        object.__setattr__(self, "seed", int64(self.seed))
        object.__setattr__(self, "channels", tuple(sorted(channels, key=lambda c: c.model)))
        keep = self.record
        if isinstance(keep, frozenset):
            keep = frozenset(map(int, integers64(keep)))
        else:
            keep = boolean(keep)
        object.__setattr__(self, "record", keep)

    @property
    def random_stream(self):
        return EVENT_STREAM, self.sample_group, str(self.seed)

    def for_species(self, species):
        selected = tuple(c for c in self.channels if c.projectile == species)
        if not selected:
            raise ValueError(f"Missing collision model for {species.kind}")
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
            raise ValueError("Event replay requires matching random basis, complete collisions and termination")
        previous = {}
        counts = Counter()
        models = {c.model for c in self.conditions.for_species(self.source.species)}
        rows = self.source.rows_for((e.particle_id for e in self.events), coverage="events")
        for event, row in zip(self.events, rows, strict=True):
            pid = event.particle_id
            if event.model not in models:
                raise ValueError("Collision particle or model differs from flight")
            birth, stop = self.source.time_s[row], ends[row].stop_s
            number, time = previous.get(pid, (0, birth))
            if event.number != number+1 or not time <= event.time_s or stop is None or event.time_s > stop:
                raise ValueError("Collision index or time differs from flight")
            previous[pid] = event.number, event.time_s
            counts[pid, event.model, event.zone] += 1
        if dict(counts) != self.counts:
            raise ValueError("Collision count mismatch by particle, model or gas zone")

    def require_prefix(self, other, before_s, check):
        """Compare realized interactions only through the uncontrolled part of both flights."""
        self.source.require_same_births(other.source)
        if self.conditions.record is not True or self.events is None or other.events is None:
            raise ValueError("Common history requires full collision records")
        if self.conditions != other.conditions:
            raise ValueError("Common history gas, model or random input mismatch")
        left, right = ([e for e in h.events if e.time_s < before_s] for h in (self, other))
        if len(left) != len(right):
            raise ValueError("Different pre-control collision counts")

        def signature(e):
            return e.particle_id, e.number, e.model, e.zone, tuple(s for s, _ in e.result.products)

        def velocities(e):
            rows = e.incoming_m_s, e.target_m_s, e.result.primary_m_s, e.result.neutral_m_s
            return [x for x in rows if x is not None]+[v for _, v in e.result.products]

        for a, b in zip(left, right, strict=True):
            if (signature(a) != signature(b) or abs(a.time_s-b.time_s) > check.time_atol_s
                    or not np.allclose(a.position_m, b.position_m, rtol=0, atol=check.position_atol_m)
                    or not np.allclose(velocities(a), velocities(b), rtol=0, atol=check.velocity_atol_m_s)):
                raise ValueError(f"Different pre-control collision history for particle {a.particle_id} event {a.number}")
