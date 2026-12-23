"""Weighted populations, repeated events and distributions. No instrument or file conventions."""

from math import fsum
from typing import NamedTuple

import numpy as np

from ..particles.release import ids, named_groups
from ..physics.quantities import array64, immutable, real64, vector


def mixture_weights(releases, *, fractions):
    """Relative contributions for the specified input population, before any losses."""
    groups = named_groups(releases)
    if not groups or set(groups) != set(fractions) or len({g.state_kind for g in groups.values()}) != 1:
        raise ValueError("Specify all abundances on a common basis")
    shares = {name: real64(value) for name, value in fractions.items()}
    if min(shares.values()) < 0 or abs(fsum(shares.values()) - 1) > 1e-12:
        raise ValueError("Abundances must be nonnegative and sum to one")
    result = {}
    for name, group in groups.items():
        group.require_population()
        total = tally(group.weight).weight
        if group.weight_kind not in ("relative", "importance") or not total:
            raise ValueError("Mixed abundances require positive total weights per population")
        result[name] = immutable(group.weight/total * shares[name])
    return result


class Tally(NamedTuple):
    count: int
    weight: float

    def weight_ratio_to(self, denominator):
        return self.weight / denominator.weight if denominator.weight else None

    def count_ratio_to(self, denominator):
        return self.count / denominator.count if denominator.count else None


def tally(weights):
    w = array64(weights)
    if w.ndim != 1 or np.any(w < 0):
        raise ValueError("Expected 1D nonnegative weights")
    try:
        return Tally(len(w), fsum(w))
    except OverflowError as error:
        raise ValueError("Total weight exceeds float64 range") from error


class EventTotals(NamedTuple):
    population: Tally
    parents: Tally
    events: Tally

    @property
    def parent_fraction(self):
        return self.parents.weight_ratio_to(self.population)

    @property
    def event_yield(self):
        return self.events.weight_ratio_to(self.population)


def event_totals(source, *, parent_rows):
    """Use birth rows already resolved by the observation or by source.rows_for."""
    source.require_population()
    rows = ids(parent_rows)
    if np.any((rows < 0) | (rows >= len(source.weight))):
        raise ValueError("Event population row out of bounds")
    unique = np.unique(rows)
    parents = tally(source.weight[unique])
    events = parents if len(unique) == len(rows) else tally(source.weight[rows])
    return EventTotals(tally(source.weight), parents, events)


def product_rows(source, descendants, events, *, selected):
    """Align selected inherited-weight product keys to rows of the complete original population."""
    from ..particles.provenance import primary_keys

    if source.state_kind == "secondary":
        raise ValueError("Yield requires original incident population")
    groups = named_groups((source, *descendants))
    keys, weights = [], []
    for name, numbers in selected.items():
        if name not in groups or groups[name].state_kind != "secondary":
            raise ValueError("Select actual products by population name")
        group = groups[name]
        if (group.weight_kind, group.weight_basis) != (source.weight_kind, source.weight_basis):
            raise ValueError("Product and original weight basis mismatch")
        rows = group.rows_for(numbers, coverage="subset")
        keys.extend((name, pid) for pid in group.particle_id[rows])
        weights.extend(group.weight[rows])
    roots = primary_keys(groups.values(), events, products=keys)
    if any(name != source.cohort for name, _ in roots):
        raise ValueError("Selected products include unrelated parents")
    rows = source.rows_for((pid for _, pid in roots), coverage="events")
    if not np.array_equal(weights, source.weight[rows]):
        raise ValueError("Products lack inherited weights, specify measurement basis")
    return tuple(keys), rows


def product_totals(source, descendants, events, *, selected):
    """Target products per original birth, for cascades with inherited weights."""
    _, rows = product_rows(source, descendants, events, selected=selected)
    return event_totals(source, parent_rows=rows)


def transported_charge_c(source, *, particle_ids):
    """Signed charge of a unique selected subset with calibrated particle counts."""
    source.require_population()
    if source.weight_kind != "count":
        raise ValueError("Transported charge requires physical particle count")
    rows = source.rows_for(particle_ids, coverage="subset")
    return real64(tally(source.weight[rows]).weight * source.species.charge_c)


def particle_rate(source, *, particle_ids, duration_s=None):
    """Selected particles per second over the specified exposure, including inactive time."""
    source.require_population()
    rows = source.rows_for(particle_ids, coverage="subset")
    weight = tally(source.weight[rows]).weight
    if source.weight_kind == "rate" and duration_s is None:
        return weight
    if source.weight_kind != "count" or duration_s is None or real64(duration_s) <= 0:
        raise ValueError("Rate requires production rate or physical count and positive duration")
    return real64(weight / float(duration_s))


def mean_current_a(source, *, particle_ids, duration_s=None):
    """Contribution in the selected transport direction. Do not divide rates twice."""
    rate = particle_rate(source, particle_ids=particle_ids, duration_s=duration_s)
    return real64(rate * source.species.charge_c)


class Occupancy(NamedTuple):
    time_s: np.ndarray
    particle_ids: np.ndarray
    inside: np.ndarray
    counts: np.ndarray
    weights: np.ndarray

    def peak_times_s(self, window_s):
        """All positive maxima by weight in the closed window, in time order."""
        start, stop = vector(window_s, 2)
        i = self.time_s.searchsorted(start)
        j = self.time_s.searchsorted(stop, side="right")
        if i >= j:
            raise ValueError("Invalid occupancy window or no candidates")
        w = self.weights[i:j]
        if not np.isfinite(w).all():
            raise ValueError("Missing candidate samples prevent trigger selection")
        return immutable(self.time_s[i:j][(w > 0) & (w == w.max())])

    def ids_at(self, time_s):
        t = real64(time_s)
        i = np.searchsorted(self.time_s, t)
        if i == len(self.time_s) or self.time_s[i] != t or np.isnan(self.counts[i]):
            raise ValueError("Unrecorded or missing occupancy sample")
        return self.particle_ids[self.inside[i]]


def occupancy(snapshots, *, mask):
    """Count in a region defined by the caller. A missing sample invalidates that instant."""
    from ..tracing.snapshots import SampleStatus

    snapshots.source.require_population()
    region = np.asarray(mask)
    if region.shape != snapshots.status.shape or region.dtype != np.bool_:
        raise ValueError("Occupancy region requires boolean per sample")
    inside = (snapshots.status == SampleStatus.PRESENT) & region
    counts = inside.sum(axis=1)
    w = snapshots.source.weight[snapshots.parent_rows]
    # Keep ties invariant under a permutation of the columns.
    weights = (counts*w[0] if len(w) and np.all(w == w[0])
               else np.array([fsum(w[row]) for row in inside]))
    missing = np.any(snapshots.unresolved, axis=1)
    if missing.any():
        counts = np.where(missing, np.nan, counts)
        weights[missing] = np.nan
    return Occupancy(snapshots.time_s, snapshots.particle_ids, immutable(inside.view(np.uint8)).view(bool),
                     immutable(counts), immutable(weights))


class Residence(NamedTuple):
    intervals_s: tuple[tuple[float, float], ...]
    observed_s: float
    open_at_end: bool


def residence(*, window_s, initially_inside, times_s, entering):
    """One particle. All directed boundary events in (start, stop], including returns."""
    start, stop = vector(window_s, 2)
    times, signs = array64(times_s), np.asarray(entering)
    if (type(initially_inside) not in (bool, np.bool_) or start >= stop or times.ndim != 1
            or signs.shape != times.shape or (times.size and signs.dtype.kind != "b")
            or np.any(np.diff(times) <= 0) or np.any((times <= start) | (times > stop))):
        raise ValueError("Provide definite initial membership and ordered boundary events")
    since = start if initially_inside else None
    intervals = []
    for t, inward in zip(times, signs):
        if inward == (since is not None):
            raise ValueError("Missing or repeated crossing")
        if inward:
            since = float(t)
        else:
            intervals.append((since, float(t)))
            since = None
    if since is not None:
        intervals.append((since, stop))
    return Residence(tuple(intervals), fsum(b-a for a, b in intervals), since is not None)


def time_utilization(*, window_s, intervals_s):
    """Union of active intervals clipped to the actual elapsed clock, including idle time."""
    start, stop = vector(window_s, 2)
    if start >= stop:
        raise ValueError("Positive elapsed time required")
    right, durations = start, []
    for a, b in sorted(vector(interval, 2) for interval in intervals_s):
        if a > b:
            raise ValueError("Reversed operating interval")
        end = min(stop, b)
        if end > max(a, right):
            durations.append(end-max(a, right))
            right = end
    return fsum(durations)/(stop-start)


class CoverageWindow(NamedTuple):
    lower: float
    upper: float
    rows: np.ndarray
    fraction: float


def coverage_window(source, values, *, particle_ids, minimum_fraction=None, width=None):
    """Shortest closed interval or greatest weight in a given width. Ties go to the left.

    One observed value per contributing birth. Rows address the supplied observations.
    Endpoints describe the actual occupied span, even for a fixed gate width.
    """
    source.require_population()
    rows = source.rows_for(particle_ids, coverage="subset")
    x, total = array64(values), tally(source.weight).weight
    if x.shape != rows.shape or not total or (width is None) == (minimum_fraction is None):
        raise ValueError("Align observations and specify one window objective on a positive population")
    shortest = width is None
    limit = real64(minimum_fraction if shortest else width)
    if limit < 0 or shortest and not 0 < limit <= 1:
        raise ValueError("Specify a nonnegative width or original fraction in (0, 1]")
    if not len(x):
        return None
    points, inverse = np.unique(x, return_inverse=True)
    # Binary denominators are powers of two. Exact running sums avoid losing a
    # small tail when adding then removing a much larger weight (including q=1).
    scale = max(value.as_integer_ratio()[1] for value in source.weight)
    weights = [0]*len(points)
    for cell, value in zip(inverse.ravel(), source.weight[rows], strict=True):
        n, d = value.as_integer_ratio()
        weights[cell] += n*(scale//d)
    if shortest and limit == 1 and np.count_nonzero(source.weight[rows]) < np.count_nonzero(source.weight):
        return None
    best, score, left, mass = None, float("inf"), 0, 0
    all_mass = sum(weights)
    for right, value in enumerate(points):
        mass += weights[right]
        while left <= right:
            span = value-points[left]
            # Compare the reported fraction itself. Multiplying 0.07 by 100
            # would incorrectly reject exactly seven out of a hundred.
            if shortest and (mass < all_mass if limit == 1 else mass/scale/total < limit):
                break
            if shortest or span <= limit:
                objective = span if shortest else -mass
                if objective < score:
                    best, score = (points[left], value), objective
                if not shortest:
                    break
            mass -= weights[left]
            left += 1
    if best is None:
        return None
    a, b = best
    selected = np.flatnonzero((x >= a) & (x <= b))
    return CoverageWindow(float(a), float(b), immutable(selected), fsum(source.weight[rows[selected]])/total)


def bin_indices(x, edges):
    """Array inputs. Left closed except for the inclusive final right endpoint."""
    if edges.ndim != 1 or len(edges) < 2 or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("Specify strictly increasing bin edges")
    if x.min() < edges[0] or x.max() > edges[-1]:
        raise ValueError("Bins do not cover all samples")
    return np.searchsorted(edges[1:-1], x, side="right")


class Moments(NamedTuple):
    sample: Tally
    effective_count: float
    mean: np.ndarray
    covariance: np.ndarray

    @property
    def sigma(self):
        return np.sqrt(self.covariance.diagonal())

    @property
    def rms(self):
        """About the supplied origin, including the displacement of the mean."""
        return np.hypot(self.mean, self.sigma)


def moments(values, *, weights):
    """Population moments. Rows are samples, columns are observables, even for one column."""
    return _centered_moments(values, weights)[0]


def _centered_moments(values, weights):
    """Retain the weighted deviations for rank/area before rounding the absolute mean."""
    x, w = array64(values), array64(weights)
    sample = tally(w)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[1] or len(x) != sample.count or not sample.weight:
        raise ValueError("Distribution requires aligned weights with positive total")
    # Center before averaging to retain small spreads on a large clock offset.
    positive = w > 0
    if not positive.all():
        x, w = x[positive], w[positive]
    p = w / sample.weight
    with np.errstate(over="raise", invalid="raise"):
        offset = x[np.argmax(p)]
        delta = x - offset
        center = p @ delta
        delta -= center
        delta *= np.sqrt(p)[:, None]
        covariance = delta.T @ delta
        return Moments(sample, 1. / float(p @ p), immutable(offset + center), immutable(covariance)), delta


def weighted_quantiles(values, *, weights, probabilities):
    """Left inverse of the empirical CDF, including for equal weights."""
    x, w, q = array64(values), array64(weights), array64(probabilities)
    sample = tally(w)
    if x.shape != w.shape or not sample.weight:
        raise ValueError("Quantiles require aligned weights with positive total")
    if q.ndim != 1 or np.any((q < 0) | (q > 1)):
        raise ValueError("Expected 1D probabilities in [0, 1]")
    order = np.argsort(x, kind="stable")
    order = order[w[order] > 0]
    cumulative = np.cumsum(w[order])
    index = np.searchsorted(cumulative, q * cumulative[-1])
    index[q == 1] = len(order)-1
    return x[order[index]]
