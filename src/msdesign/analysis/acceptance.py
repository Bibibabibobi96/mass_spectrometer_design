"""An explicitly defined task for each birth, independent of physical terminal states."""

from dataclasses import dataclass
from math import fsum, prod
from typing import NamedTuple

import numpy as np

from ..particles.release import ParticleRelease, ids
from ..physics.quantities import array64, immutable
from .population import Tally, bin_indices, tally


@dataclass(frozen=True, eq=False, kw_only=True)
class Outcomes:
    """One exhaustive partition for a stated task. No implicit failure for an absent ID."""
    source: ParticleRelease
    passed_ids: np.ndarray
    failed_ids: np.ndarray
    pending_ids: np.ndarray
    missing_ids: np.ndarray

    def __post_init__(self):
        self.source.require_population()
        for field in ("passed_ids", "failed_ids", "pending_ids", "missing_ids"):
            object.__setattr__(self, field, ids(getattr(self, field)))
        self.source.rows_for(np.concatenate(self.groups), coverage="complete")

    @property
    def groups(self):
        return self.passed_ids, self.failed_ids, self.pending_ids, self.missing_ids

    def totals(self):
        w = self.source.weight
        return OutcomeTotals(tally(w), *(tally(w[self.source.rows_for(g, coverage="events")])
                                         for g in self.groups))

    def combine(self, *others, require):
        """Conjunction or union over one birth population. A conclusive outcome takes priority."""
        if require not in ("all", "any") or not others:
            raise ValueError("Combine at least two outcomes with all or any")
        flags = np.zeros((4, len(self.source.particle_id)), dtype=bool)
        for task in (self, *others):
            if task.source is not self.source:
                task.source.rows_for(self.source.particle_id, coverage="complete")
                self.source.require_same_births(task.source.batch(self.source.particle_id))
            for seen, group in zip(flags, task.groups, strict=True):
                seen[self.source.rows_for(group, coverage="events")] = True
        success, failure, pending, missing = flags
        decision = failure if require == "all" else success
        opposite = ~(decision | pending | missing)
        passed, failed = (opposite, decision) if require == "all" else (decision, opposite)
        ids = self.source.particle_id
        return Outcomes(source=self.source, passed_ids=ids[passed], failed_ids=ids[failed],
                        missing_ids=ids[missing & ~decision], pending_ids=ids[pending & ~decision & ~missing])


class OutcomeTotals(NamedTuple):
    population: Tally
    passed: Tally
    failed: Tally
    pending: Tally
    missing: Tally

    @property
    def bounds(self):
        """Bounds from unresolved outcomes, not a statistical confidence interval."""
        w = self.population.weight
        if not w:
            return None
        possible = fsum((self.passed.weight, self.pending.weight, self.missing.weight))
        return self.passed.weight/w, min(1., possible/w)


class AcceptanceMap(NamedTuple):
    """Only occupied cells. sample_cells indexes these rows in ORIGINAL birth order."""
    edges: tuple[np.ndarray, ...]
    cells: np.ndarray
    sample_cells: np.ndarray
    counts: np.ndarray
    weight: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def integral(self, *, cell_measures):
        """Integrate conditional probabilities with explicitly supplied measures, in cells order."""
        measure = array64(cell_measures)
        if (len(self.cells) != prod(len(e)-1 for e in self.edges) or not np.all(self.weight > 0)
                or measure.shape != self.weight.shape or np.any(measure < 0)):
            raise ValueError("Acceptance integral requires full grid, positive weights and nonnegative measures")
        return fsum(measure*self.lower), fsum(measure*self.upper)


def acceptance_map(outcomes, coordinates, *, particle_ids, edges, sample_weights):
    """Per-cell conditional success bounds. Sampling weights need not be the incident beam weights."""
    rows = outcomes.source.rows_for(particle_ids, coverage="complete")
    x, w = array64(coordinates), array64(sample_weights)
    axes = tuple(immutable(array64(e)) for e in edges)
    if x.ndim == 1:
        x = x[:, None]
    if not axes or x.shape != (len(rows), len(axes)) or w.shape != rows.shape or not len(w):
        raise ValueError("Acceptance rows must match coordinates, weights and original particles")
    tally(w)
    index = np.empty(x.shape, dtype=np.int64)
    for j, axis in enumerate(axes):
        index[rows, j] = bin_indices(x[:, j], axis)
    cells, cell, counts = np.unique(index, axis=0, return_inverse=True, return_counts=True)
    cell = cell.reshape(-1)
    weights = np.empty_like(w)
    weights[rows] = w
    # Sum disjoint contributions once, in birth order. Independent sums of a subset
    # and its total in different orders can give a probability greater than one.
    status = np.zeros(len(rows), dtype=np.intp)
    for code, selected in enumerate((outcomes.passed_ids, outcomes.failed_ids), 1):
        status[outcomes.source.rows_for(selected, coverage="events")] = code
    unknown, passed, failed = np.bincount(
        status*len(cells) + cell, weights=weights, minlength=3*len(cells)).reshape(3, -1)
    possible = passed + unknown
    total = possible + failed
    low, high = (np.divide(a, total, out=np.full_like(total, np.nan), where=total > 0)
                 for a in (passed, possible))
    return AcceptanceMap(axes, *map(immutable, (cells, cell, counts, total, low, high)))
