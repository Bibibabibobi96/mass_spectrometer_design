"""An explicitly defined task for each birth, independent of physical terminal states."""

from dataclasses import dataclass, replace
from math import fsum, prod
from typing import NamedTuple

import numpy as np

from ..particles.release import ParticleRelease, ids
from ..physics.quantities import array64, immutable
from ..tracing.motion import MotionOrigin
from .population import Tally, bin_indices, tally
from .transfer import Axis, physical_axes


@dataclass(frozen=True, eq=False, kw_only=True)
class Outcomes:
    """One exhaustive partition for a stated task. No implicit failure for an absent ID."""
    source: ParticleRelease
    passed_ids: np.ndarray
    failed_ids: np.ndarray
    pending_ids: np.ndarray
    missing_ids: np.ndarray
    origin: MotionOrigin | None = None

    def __post_init__(self):
        self.source.require_population()
        if self.origin is not None:
            self.source.require_same_births(self.origin.source)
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

    def reweighted_totals(self, particle_ids, factors, *, basis):
        """Only for unchanged dynamics and task, including any feedback or collective fields."""
        target = self.source.reweighted(particle_ids, factors, basis=basis)
        return replace(self, source=target, origin=None).totals()

    def combine(self, *others, require, basis="motion"):
        """One motion by default. Explicit birth comparisons do not prove a joint trajectory."""
        if require not in ("all", "any") or not others or basis not in ("motion", "births"):
            raise ValueError("Combine at least two outcomes with all or any")
        flags = np.zeros((4, len(self.source.particle_id)), dtype=bool)
        for task in (self, *others):
            if basis == "motion":
                if self.origin is None:
                    raise ValueError("Joint flight requires motion evidence")
                self.origin.require_same(task.origin)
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
        return Outcomes(source=self.source, origin=self.origin if basis == "motion" else None,
                        passed_ids=ids[passed], failed_ids=ids[failed],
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


class Coverage(NamedTuple):
    """Conditional estimate for the original target. -1 denotes unsupported rows, never a cell."""
    target: ParticleRelease
    target_cells: np.ndarray
    cell_weight: np.ndarray
    unsupported: Tally
    bounds: tuple[float, float]


class AcceptanceMap(NamedTuple):
    """Only occupied cells. sample_cells indexes these rows in ORIGINAL birth order."""
    edges: tuple[np.ndarray, ...]
    cells: np.ndarray
    sample_cells: np.ndarray
    counts: np.ndarray
    weight: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    outcomes: Outcomes
    axes: tuple[Axis, ...]
    sample_weights: np.ndarray

    def coverage(self, target, coordinates, *, particle_ids, axes, supported):
        """Approve rows only for matching task, motion and conditional laws within each cell.

        A hole, an empty cell or a point beyond an edge always contributes [0, 1].
        This bounds missing evidence, not finite-sample error.
        """
        target.require_population()
        if physical_axes(axes) != self.axes:
            raise ValueError("Coverage requires identical named axes, units and locations")
        rows = target.rows_for(particle_ids, coverage="complete")
        x, valid = array64(coordinates), np.asarray(supported)
        if x.ndim == 1:
            x = x[:, None]
        total = tally(target.weight).weight
        if (not total or x.shape != (len(rows), len(self.edges))
                or valid.dtype != bool or valid.shape != rows.shape):
            raise ValueError("Align target coordinates and conditional support with positive total weight")
        inside = valid.copy()
        for column, e in zip(x.T, self.edges, strict=True):
            inside &= (column >= e[0]) & (column <= e[-1])
        lookup = np.full(len(rows), -1, dtype=np.int64)
        if inside.any():
            index = np.column_stack([bin_indices(column, e)
                                     for column, e in zip(x[inside].T, self.edges, strict=True)])
            cells = {tuple(key): i for i, key in enumerate(self.cells) if self.weight[i] > 0}
            lookup[rows[inside]] = [cells.get(tuple(key), -1) for key in index]
        known = lookup >= 0
        missing = tally(target.weight[~known])
        weights = np.bincount(lookup[known], weights=target.weight[known],
                              minlength=len(self.cells)).astype(np.float64, copy=False)
        used = weights > 0
        low = fsum(weights[used]*self.lower[used])
        high = fsum(weights[used]*self.upper[used]) + missing.weight
        return Coverage(target, immutable(lookup), immutable(weights),
                        missing, (min(1., low/total), min(1., high/total)))

    def integral(self, *, cell_measures):
        """Integrate conditional probabilities with explicitly supplied measures, in cells order."""
        measure = array64(cell_measures)
        if (len(self.cells) != prod(len(e)-1 for e in self.edges) or not np.all(self.weight > 0)
                or measure.shape != self.weight.shape or np.any(measure < 0)):
            raise ValueError("Acceptance integral requires full grid, positive weights and nonnegative measures")
        return fsum(measure*self.lower), fsum(measure*self.upper)


def acceptance_map(outcomes, coordinates, *, particle_ids, edges, sample_weights, axes=None):
    """Per-cell conditional success bounds. Sampling weights need not be the incident beam weights."""
    rows = outcomes.source.rows_for(particle_ids, coverage="complete")
    x, w = array64(coordinates), array64(sample_weights)
    labels = () if axes is None else physical_axes(axes)
    axes = tuple(immutable(array64(e)) for e in edges)
    if labels and len(labels) != len(axes):
        raise ValueError("Name each acceptance coordinate")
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
    return AcceptanceMap(axes, *map(immutable, (cells, cell, counts, total, low, high)),
                         outcomes, labels, immutable(weights))
