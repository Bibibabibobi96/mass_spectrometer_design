"""Blind attribution on observed coordinates. No particle identities or simulated losses."""

from bisect import bisect_left, bisect_right
from heapq import heappop, heappush
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from ...physics.quantities import array64, immutable, real64, vector
from ...physics.time import PulseTimes, clock


def possible_origins(time_s, *, windows_s):
    """All compatible labels per detection. Closed bounds include timing uncertainty."""
    times = array64(time_s)
    if times.ndim != 1 or not windows_s:
        raise ValueError("Specify a time vector and labelled intervals")
    candidates = [[] for _ in times]
    order = np.argsort(times, kind="stable")
    ticks = times[order]
    for label, interval in windows_s.items():
        first, last = vector(interval, 2)
        if first > last:
            raise ValueError("Reversed candidate interval")
        for i in order[ticks.searchsorted(first):ticks.searchsorted(last, 'right')]:
            candidates[i].append(label)
    return tuple(map(tuple, candidates))


class Candidate(NamedTuple):
    pulse: int
    branch: str
    delay_s: tuple[float, float]
    marginal: bool

    def mass_range(self, calibration, *, axis, condition, polarity, position_method, acquired_s=None):
        """Map a compatible flight-time interval on one validated monotone branch."""
        if (axis.quantity, axis.unit) != ("flight_time", "s"):
            raise ValueError("Match candidate delays to a time-of-flight calibration")
        calibration.require(axis, condition, polarity, self.branch, acquired_s=acquired_s,
                            position_method=position_method)
        return tuple(sorted(calibration.mass_per_charge(self.delay_s)))


class Attribution(NamedTuple):
    """References to the supplied pulse rows. A candidate is not a measured count."""
    candidates: tuple[Candidate, ...]
    gaps: tuple[str, ...]

    def status(self, *, by="source"):
        if by not in ("source", "pulse", "branch"):
            raise ValueError("Choose pulse, branch or the joint source")

        def label(c):
            return (c.pulse, c.branch) if by == "source" else getattr(c, by)

        possible = {label(c) for c in self.candidates}
        stable = {label(c) for c in self.candidates if not c.marginal}
        if len(stable) > 1:
            return "ambiguous"
        if stable != possible:
            return "numerically unresolved"
        if self.gaps:
            return "incomplete"
        return "unique" if stable else "unexplained"


def arrivals(time_s, pulses: PulseTimes, *, delays_s, missing, measurement_s, numerical_s, reference=None):
    """Closed branch limits include path, clock and response delays in the same reference.

    Supply unresolved physical coverage explicitly, even if the list is empty.
    Check the entire possible start interval, including history before acquisition.
    """
    t, u, e = map(real64, (time_s, measurement_s, numerical_s))
    if min(u, e) < 0 or not delays_s or isinstance(missing, str):
        raise ValueError("Specify bounds, nonnegative errors and physical gaps")
    gaps = list(missing)
    if any(not isinstance(x, str) or not x.strip() for x in (*gaps, *delays_s)):
        raise ValueError("Identify every branch and unresolved condition")
    starts = pulses.time_s
    out = []
    first, last = t-u, t+u
    for name, span in delays_s.items():
        low, high = vector(span, 2)
        if not pulses.covers(first-e, last+e, delays_s=(low, high), reference=reference):
            gaps.append(f"{name}: pulse history")
        # Test the forward sum. Subtracting a long delay can lose an exact endpoint.
        i = bisect_left(starts, first-e, key=lambda p: p+high)
        j = bisect_right(starts, last+e, key=lambda p: p+low)
        for row in range(i, j):
            p = starts[row]
            delay = tuple(min(high, max(low, x-p)) for x in (first-e, last+e))
            marginal = p+high < first+e or p+low > last-e
            out.append(Candidate(row, name, delay, bool(marginal)))
    return Attribution(tuple(out), tuple(gaps))


def delay_pairs(left_s, right_s, *, reference_s, propagation_s, tolerance_s):
    """All compatible end pairs for one hit reference. Rows may occur in competing pairs."""
    left, right = clock(left_s, events=True), clock(right_s, events=True)
    t, d, u = map(real64, (reference_s, propagation_s, tolerance_s))
    if d <= 0 or u < 0:
        raise ValueError("Specify a delay line time and a nonnegative sum error")
    pairs = []
    for i in range(left.searchsorted(t-u), left.searchsorted(t+d+u, "right")):
        center = t+d-(left[i]-t)
        for j in range(right.searchsorted(max(t, center)-u),
                       right.searchsorted(min(t+d, center)+u, "right")):
            pairs.append((i, j))
    return immutable(np.asarray(pairs, dtype=np.int64).reshape(-1, 2))


def _paired_rows(y, low, high):
    """Pair all coordinates of a hit together. Index the first axis to limit the search."""
    order = np.argsort(y[:, 0])
    first = y[order, 0]
    edges = []
    for a, b in zip(low, high):
        rows = order[first.searchsorted(a[0]):first.searchsorted(b[0], "right")]
        match = rows[np.all((y[rows] >= a) & (y[rows] <= b), axis=1)]
        if not match.size:
            return False
        edges.append(match)
    columns = np.concatenate(edges)
    indptr = np.cumsum([0, *map(len, edges)])
    graph = csr_matrix((np.ones(columns.size, dtype=bool), columns, indptr), shape=(len(y), len(y)))
    return np.all(maximum_bipartite_matching(graph) >= 0)


def compatible_patterns(observed, predictions, *, tolerance):
    """Test complete unordered peak sets across settings, without assuming prior pairing.

    A setting has one row per resolved peak, optionally with several coordinates.
    Supply joint errors per coordinate or per row. Blends need a forward signal model.
    """
    if not observed or not predictions or observed.keys() != tolerance.keys():
        raise ValueError("Require matched settings and explicit predicted patterns")

    def fits(measured, expected, error):
        y, x, u = map(array64, (measured, expected, error))
        if (x.ndim not in (1, 2) or x.shape[1:] == (0,) or y.ndim != x.ndim
                or y.shape[1:] != x.shape[1:] or u.shape not in (x.shape, x.shape[1:])
                or np.any(u < 0)):
            raise ValueError("Specify peak vectors and nonnegative errors")
        if not x.size or x.size != y.size:
            return x.size == y.size
        if x.ndim == 2:
            return _paired_rows(y, x-u, x+u)
        # Match the next observation to the earliest ending available interval.
        # This leaves every later-ending option open without a dense pairing graph.
        spans = sorted(zip(x-u, x+u))
        ends, i = [], 0
        for value in np.sort(y):
            while i < len(spans) and spans[i][0] <= value:
                heappush(ends, spans[i][1])
                i += 1
            if not ends or heappop(ends) < value:
                return False
        return True

    valid = []
    for key, pattern in predictions.items():
        if pattern.keys() != observed.keys():
            raise ValueError("Missing prediction for an experimental condition")
        if all(fits(y, pattern[k], tolerance[k]) for k, y in observed.items()):
            valid.append(key)
    return tuple(valid)
