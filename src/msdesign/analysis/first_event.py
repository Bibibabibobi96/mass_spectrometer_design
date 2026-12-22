"""First-event estimates on an unchanged, prescribed path. All times on the experiment clock."""
from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, immutable, real64


@dataclass(frozen=True)
class Exposure:
    """One row per interval, one column per competing process. Rates constant within each row."""
    edges_s: np.ndarray
    rates_s_inv: np.ndarray

    def __post_init__(self):
        edges, rates = array64(self.edges_s), array64(self.rates_s_inv)
        if (edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0) or rates.ndim != 2
                or rates.shape[0] != len(edges)-1 or not rates.shape[1] or np.any(rates < 0)):
            raise ValueError("Provide increasing times and nonnegative interval rates for every channel")
        object.__setattr__(self, "edges_s", immutable(edges))
        object.__setattr__(self, "rates_s_inv", immutable(rates))

    @classmethod
    def from_path(cls, edges_s, velocities_m_s, *, gas, channels):
        """Use representative velocities per interval and a common homogeneous constituent."""
        from ..physics.collisions.rates import collision_rate
        channels = tuple(channels)
        if not channels or len({c.projectile for c in channels}) != 1 or len({
                (c.process, c.threshold_j) for c in channels}) != len(channels):
            raise ValueError("Require distinct competing channels of one projectile")
        return cls(edges_s, [[collision_rate(c, gas, velocity) for c in channels] for velocity in velocities_m_s])

    @property
    def depth(self):
        return self.rates_s_inv.sum(axis=1)*np.diff(self.edges_s)

    @property
    def probabilities(self):
        """Unconditional probability mass by interval and reaction, including prior survival."""
        tau = self.depth
        total = self.rates_s_inv.sum(axis=1, keepdims=True)
        fraction = np.divide(self.rates_s_inv, total, out=np.zeros_like(self.rates_s_inv), where=total > 0)
        return (-np.expm1(-tau)*np.exp(-np.r_[0., np.cumsum(tau[:-1])]))[:, None]*fraction

    def conditional(self, channel, quantiles, *, parent_weight):
        """Stratified or uniform draws conditional on this channel first. Return times and weights."""
        q, weight = array64(quantiles), real64(parent_weight)
        if q.ndim != 1 or not len(q) or np.any((q < 0) | (q >= 1)) or weight < 0:
            raise ValueError("Require one or more quantiles in [0,1) and nonnegative parent weight")
        if type(channel) is not int or not 0 <= channel < self.rates_s_inv.shape[1]:
            raise ValueError("Unknown reaction column")
        masses = self.probabilities[:, channel]
        ends = np.cumsum(masses)
        if not ends[-1]:
            raise ValueError("No first-event probability for this channel")
        x = np.minimum(q*ends[-1], np.nextafter(ends[-1], 0.))
        rows = np.searchsorted(ends, x, side="right")
        u = (x-np.r_[0., ends[:-1]][rows])/masses[rows]
        fraction = np.minimum(u, np.nextafter(1., 0.))*(-np.expm1(-self.depth[rows]))
        dt = -np.log1p(-fraction)/self.rates_s_inv[rows].sum(axis=1)
        return self.edges_s[rows] + dt, np.full(len(q), weight*ends[-1]/len(q))
