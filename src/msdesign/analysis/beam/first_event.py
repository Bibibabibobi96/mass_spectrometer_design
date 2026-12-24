"""First-event estimates on an unchanged, prescribed path. All times on the experiment clock."""
from dataclasses import dataclass

import numpy as np

from ...physics.collisions.rates import collision_rate
from ...physics.quantities import array64, immutable, real64


def conditional_contributions(source, samples, *, parent_by_id, selected_ids):
    """Selected first-event weights in original birth order, including all zero contributions."""
    source.require_population()
    samples.require_population()
    if source.state_kind == "secondary" or (samples.state_kind, samples.weight_kind) != ("secondary", "importance"):
        raise ValueError("Require original parents and weighted conditional products")
    order = samples.rows_for(parent_by_id, coverage="complete")
    rows = np.empty(len(order), dtype=np.intp)
    rows[order] = source.rows_for(parent_by_id.values(), coverage="events")
    if np.any(samples.time_s < source.time_s[rows]):
        raise ValueError("Conditional product precedes its parent")
    n = len(source.weight)
    total = np.bincount(rows, weights=samples.weight, minlength=n)
    if np.any(~np.isfinite(total) | ((total > source.weight) &
                                    ~np.isclose(total, source.weight, rtol=1e-12, atol=0))):
        raise ValueError("First-event samples exceed parent weight")
    keep = samples.rows_for(selected_ids, coverage="subset")
    return immutable(np.bincount(rows[keep], weights=samples.weight[keep], minlength=n).astype(float, copy=False))


def _rates(velocities, gas, channels):
    if not channels or len({c.projectile for c in channels}) != 1 or len({
            (c.process, c.threshold_j) for c in channels}) != len(channels):
        raise ValueError("Require distinct competing channels of one projectile")
    return [[collision_rate(c, gas, velocity) for c in channels] for velocity in velocities]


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
        return cls(edges_s, _rates(velocities_m_s, gas, tuple(channels)))

    @classmethod
    def from_track(cls, track, *, windows_s, max_gap_s, gas, channels):
        """One gas in declared visits, vacuum elsewhere. Keep survival across re-entry."""
        t, _, _ = track.continuous_columns()
        if track.breaks(max_gap_s).size:
            raise ValueError("Sample gap exceeds the declared interpolation limit")
        visits = array64(windows_s)
        if (visits.ndim != 2 or visits.shape[1] != 2 or not len(visits)
                or visits[0, 0] < t[0] or visits[-1, 1] > t[-1]
                or np.any(visits[:, 1] <= visits[:, 0]) or np.any(np.diff(visits.ravel()) < 0)):
            raise ValueError("Specify ordered, non-overlapping gas visits within sampled motion")
        edges = np.union1d(t, visits)
        inside = np.searchsorted(visits.ravel(), edges[:-1], side="right") % 2 == 1
        times = edges[:-1][inside] + .5*np.diff(edges)[inside]
        _, velocity = track.states_at(times, side="after", max_gap_s=max_gap_s)
        channels = tuple(channels)
        rates = np.zeros((len(edges)-1, len(channels)))
        rates[inside] = _rates(velocity, gas, channels)
        return cls(edges, rates)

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
        # Rounding an interior draw onto the exit would place it in the next medium.
        upper = np.nextafter(self.edges_s[rows+1], self.edges_s[rows])
        return np.minimum(self.edges_s[rows] + dt, upper), np.full(len(q), weight*ends[-1]/len(q))
