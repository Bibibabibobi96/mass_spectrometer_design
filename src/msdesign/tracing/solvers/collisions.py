"""An exponential clock per trajectory. Only real, committed events consume draws."""

from collections import Counter
from math import fsum
from types import MappingProxyType

import numpy as np
from scipy.optimize import brentq

from ...particles.events import event_rng, offspring
from ...physics.collisions.rates import collision_partner, collision_rate
from ...physics.collisions.scattering import scatter
from ...physics.quantities import integer, real64
from ..collisions import Collision, CollisionHistory


class CollisionLog:
    def __init__(self, conditions, source, max_products):
        self.left = None if max_products is None else integer(max_products)
        if self.left is not None and self.left < 0:
            raise ValueError("Negative product capacity")
        self.conditions, self.source = conditions, source
        self.channels = conditions.for_species(source.species)
        if any(c.process in ("exchange", "ionization") for c in self.channels):
            source.require_population()
            if not source.cohort:
                raise ValueError("Physical production requires named population")
        self.counts = Counter()
        self.pending, self.products = {}, []
        self.events = [] if conditions.record is not False else None

    def result(self):
        births, links = offspring(self.source, self.products)
        return CollisionHistory(self.source, MappingProxyType(dict(self.counts)),
                                None if self.events is None else tuple(self.events),
                                births, links, MappingProxyType(self.pending), self.conditions)


class Clock:
    def __init__(self, log, pid, pending=None):
        self.log, self.pid = log, int(pid)
        if pending is None:
            self.number = 1
            self.remaining = self.threshold()
        else:
            self.number, self.remaining = pending
            if integer(self.number) < 1 or real64(self.remaining) <= 0:
                raise ValueError("Invalid continuation event index or remaining collision state")

    def rng(self, purpose):
        c = self.log.conditions
        return event_rng(c.seed, self.log.source.cohort, self.pid, self.number, purpose,
                         sample_group=c.sample_group)

    def threshold(self):
        return float(self.rng("depth").exponential())

    def rates(self, gases, v):
        available = {g.species: g for g in gases if g.density_m3}
        channels = self.log.channels
        if available.keys() - {c.target for c in channels}:
            raise ValueError("Missing model for current gas components")
        for c in channels:
            if c.target in available:
                g = available[c.target]
                yield c, g, collision_rate(c, g, v)

    def rate(self, gases, v):
        return fsum(row[2] for row in self.rates(gases, v))

    def crossing(self, lo, hi, depth, dense):
        if depth < self.remaining:
            return None
        return brentq(lambda dt: dense(dt)[6]-self.remaining, lo, hi, xtol=np.nextafter(0., 1.))

    def interact(self, sample, t, state):
        p, v = state[:3], state[3:]
        choices = [(c, g, r) for c, g, r in self.rates(sample.gases, v) if r]
        if not choices:
            raise ArithmeticError("No valid reaction at collision, refine step")
        cum = np.cumsum([r for _, _, r in choices])
        c, g, _ = choices[np.searchsorted(cum, self.rng("channel").random()*cum[-1])]
        target = collision_partner(c, g, v, self.rng("target"))
        result = scatter(c, v, target, self.rng("scattering"))
        log = self.log
        log.counts[self.pid, c.model, sample.zone] += 1
        keep = log.conditions.record
        if keep is True or (keep and self.pid in keep):
            log.events.append(Collision(self.pid, self.number, c.model, sample.zone, t, tuple(p),
                                        tuple(v), tuple(target), result))
        if result.products:
            if log.left is not None:
                log.left -= len(result.products)
                if log.left < 0:
                    raise OverflowError("Product limit exceeded, cannot report truncated population")
            log.products.append((self.pid, self.number, c.model, t, tuple(p), result.products))
        self.number += 1
        self.remaining = self.threshold()
        return result.primary_m_s
