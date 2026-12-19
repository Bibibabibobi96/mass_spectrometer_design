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
        raise ValueError("须给出同一来源口径下所有母群的丰度")
    shares = {name: real64(value) for name, value in fractions.items()}
    if min(shares.values()) < 0 or abs(fsum(shares.values()) - 1) > 1e-12:
        raise ValueError("丰度须非负且总和为 1")
    result = {}
    for name, group in groups.items():
        group.require_population()
        total = tally(group.weight).weight
        if group.weight_kind not in ("relative", "importance") or not total:
            raise ValueError("混合丰度要求各群相对权重或修正权重总和为正")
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
        raise ValueError("权重须为一维非负数组")
    try:
        return Tally(len(w), fsum(w))
    except OverflowError as error:
        raise ValueError("总权重超出 float64 范围") from error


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
        raise ValueError("事件的母群行号越界")
    unique = np.unique(rows)
    parents = tally(source.weight[unique])
    events = parents if len(unique) == len(rows) else tally(source.weight[rows])
    return EventTotals(tally(source.weight), parents, events)


def product_totals(source, descendants, events, *, selected):
    """Target products per original birth, for cascades with inherited weights."""
    from ..particles.provenance import primary_keys

    if source.state_kind == "secondary":
        raise ValueError("产额须从原始入射群体计算")
    groups = named_groups((source, *descendants))
    keys, weights = [], []
    for name, numbers in selected.items():
        if name not in groups or groups[name].state_kind != "secondary":
            raise ValueError("须按母群名选择实际产物")
        group = groups[name]
        if (group.weight_kind, group.weight_basis) != (source.weight_kind, source.weight_basis):
            raise ValueError("产物与原始母群的权重依据不一致")
        rows = group.rows_for(numbers, coverage="subset")
        keys.extend((name, pid) for pid in group.particle_id[rows])
        weights.extend(group.weight[rows])
    roots = primary_keys(groups.values(), events, products=keys)
    if any(name != source.cohort for name, _ in roots):
        raise ValueError("所选产物并非均来自指定母群")
    rows = source.rows_for((pid for _, pid in roots), coverage="events")
    if not np.array_equal(weights, source.weight[rows]):
        raise ValueError("产物未继承原始权重，须另行指定计量依据")
    return event_totals(source, parent_rows=rows)


def transported_charge_c(source, *, particle_ids):
    """Signed charge of a unique selected subset with calibrated particle counts."""
    source.require_population()
    if source.weight_kind != "count":
        raise ValueError("输运电荷量须有实际粒子代表数")
    rows = source.rows_for(particle_ids, coverage="subset")
    return real64(tally(source.weight[rows]).weight * source.species.charge_c)


def mean_current_a(source, *, particle_ids, duration_s=None):
    """Contribution in the selected transport direction. Do not divide rates twice."""
    if source.weight_kind == "rate" and duration_s is None:
        source.require_population()
        rows = source.rows_for(particle_ids, coverage="subset")
        return real64(tally(source.weight[rows]).weight * source.species.charge_c)
    if source.weight_kind != "count" or duration_s is None or real64(duration_s) <= 0:
        raise ValueError("电流须给产生率，或给真实代表数和正的统计时长")
    return real64(transported_charge_c(source, particle_ids=particle_ids) / float(duration_s))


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
            raise ValueError("占据选择窗口无效或没有候选时刻")
        w = self.weights[i:j]
        if not np.isfinite(w).all():
            raise ValueError("占据候选时刻有缺测，无法确定触发时间")
        return immutable(self.time_s[i:j][(w > 0) & (w == w.max())])

    def ids_at(self, time_s):
        t = real64(time_s)
        i = np.searchsorted(self.time_s, t)
        if i == len(self.time_s) or self.time_s[i] != t or np.isnan(self.counts[i]):
            raise ValueError("占据时刻未记录或存在缺测")
        return self.particle_ids[self.inside[i]]


def occupancy(snapshots, *, mask):
    """Count in a region defined by the caller. A missing sample invalidates that instant."""
    from ..tracing.snapshots import SampleStatus

    snapshots.source.require_population()
    region = np.asarray(mask)
    if region.shape != snapshots.status.shape or region.dtype != np.bool_:
        raise ValueError("占据区域须为每个样本提供布尔判定")
    inside = (snapshots.status == SampleStatus.PRESENT) & region
    counts = inside.sum(axis=1)
    w = snapshots.source.weight[snapshots.parent_rows]
    # Keep ties invariant under a permutation of the columns.
    weights = (counts*w[0] if len(w) and np.all(w == w[0])
               else np.array([fsum(w[row]) for row in inside]))
    missing = np.any(snapshots.status == SampleStatus.MISSING, axis=1)
    if missing.any():
        counts = np.where(missing, np.nan, counts)
        weights[missing] = np.nan
    return Occupancy(snapshots.time_s, snapshots.particle_ids, immutable(inside.view(np.uint8)).view(bool),
                     immutable(counts), immutable(weights))


def bin_indices(x, edges):
    """Array inputs. Left closed except for the inclusive final right endpoint."""
    if edges.ndim != 1 or len(edges) < 2 or np.any(edges[1:] <= edges[:-1]):
        raise ValueError("须明确给出严格递增的分箱边界")
    if x.min() < edges[0] or x.max() > edges[-1]:
        raise ValueError("分箱未覆盖全部给定样本")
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
        raise ValueError("分布须逐行对应权重，且总权重须为正")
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
        raise ValueError("分位数须逐行对应权重，且总权重须为正")
    if q.ndim != 1 or np.any((q < 0) | (q > 1)):
        raise ValueError("分位概率须为 [0, 1] 内的一维数组")
    order = np.argsort(x, kind="stable")
    order = order[w[order] > 0]
    cumulative = np.cumsum(w[order])
    index = np.searchsorted(cumulative, q * cumulative[-1])
    index[q == 1] = len(order)-1
    return x[order[index]]
