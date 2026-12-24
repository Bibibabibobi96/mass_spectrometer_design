"""Explicit forward models and conditional recovery from observable records."""

from bisect import bisect_left
from typing import NamedTuple

import numpy as np
from scipy.fft import irfft, rfft
from scipy.optimize import lsq_linear
from scipy.sparse import csc_matrix, issparse

from ...measurement.spectra import BinnedSpectrum, SampledSpectrum
from ...physics.quantities import array64, boolean, immutable, real64, uniform_step
from ...physics.time import PulseTimes, clock
from .formation import complete


def pulse_matrix(edges_s, pulses: PulseTimes, delays_s, *, reference=None):
    """Identical unit impulses per effective start. No wrapping or bin interpolation."""
    edges, delays = clock(edges_s), clock(delays_s)
    if len(edges) < 2:
        raise ValueError("Require at least one acquisition bin")
    starts = pulses.time_s
    rows, offsets = [], [0]
    for delay in delays:
        if not pulses.covers(edges[0], edges[-1], delays_s=(delay, delay), right_open=True, reference=reference):
            raise ValueError("Uncovered effective starts for this measurement")
        i, k = (bisect_left(starts, edge, key=lambda p: p+delay) for edge in (edges[0], edges[-1]))
        bins = edges.searchsorted(starts[i:k]+delay, "right")-1
        rows.append(bins)
        offsets.append(offsets[-1]+len(bins))
    result = csc_matrix((np.ones(offsets[-1]), np.concatenate(rows), offsets),
                        shape=(len(edges)-1, len(delays)))
    result.sum_duplicates()
    return result


class Recovery(NamedTuple):
    observed: SampledSpectrum | BinnedSpectrum
    evidence: str
    values: np.ndarray
    predicted: np.ndarray
    rank: int | None
    condition: float | None

    @property
    def residual(self):
        return self.observed.values-self.predicted


def _inputs(observed, background, evidence):
    if (type(observed) not in (SampledSpectrum, BinnedSpectrum) or not observed.origins
            or not len(observed.values) or not isinstance(evidence, str) or not evidence.strip()):
        raise ValueError("Provide raw observations and evidence for a stable linear response")
    complete(observed)
    b = array64(background)
    if b.shape not in ((), observed.values.shape):
        raise ValueError("Match the baseline to the recorded samples")
    return array64(observed.values)-b, b


def recover(observed, response, *, evidence, background, nonnegative, weights=None,
            bounds=None):
    """Weighted least squares. Evidence identifies the independent response and validity.

    A solution is an estimate, including for deficient systems. Rank is for the
    weighted forward matrix, independent of bounds. Never densify a large sparse fit.
    """
    y, b = _inputs(observed, background, evidence)
    a = response.tocsr() if issparse(response) else array64(response)
    if (a.ndim != 2 or a.shape[0] != len(y) or not a.shape[1] or
            issparse(a) and (a.dtype.kind not in "iuf" or not np.isfinite(a.data).all())):
        raise ValueError("Require a finite real response with one row per reading")
    if issparse(a):
        a = a.astype(float, copy=False)
    matrix = a
    if weights is not None:
        w = array64(weights)
        if w.shape != y.shape or np.any(w <= 0):
            raise ValueError("Require one positive inverse variance per reading")
        root = np.sqrt(w)
        matrix = a.multiply(root[:, None]) if issparse(a) else a*root[:, None]
        y = y*root
    positive = boolean(nonnegative)
    limits = (0. if positive else -np.inf, np.inf)
    if bounds is not None:
        lo, hi = map(array64, bounds)
        if positive and np.any(lo < 0):
            raise ValueError("Negative lower bound on nonnegative quantities")
        limits = lo, hi
    rank = condition = None
    # Limit the dense diagnostic path to 2 MiB of matrix data.
    if issparse(matrix) and matrix.shape[0]*matrix.shape[1] <= 512**2:
        matrix = matrix.toarray()
    fit = lsq_linear(matrix, y, bounds=limits)
    if not fit.success:
        raise ValueError(f"Recovery did not converge: {fit.message}")
    if not issparse(matrix):
        _, _, rank, s = fit.unbounded_sol
        condition = float(s[0]/s[-1]) if rank == a.shape[1] else np.inf
    elif fit.status == 3 and fit.unbounded_sol[1] not in (0, 1, 2, 4, 5):
        raise ValueError("Sparse recovery stopped at the condition or iteration limit")
    return Recovery(observed, evidence, immutable(array64(fit.x)),
                    immutable(array64(a @ fit.x+b)), rank, condition)


def periodic_correlation(values, kernel):
    """Unnormalized cycle correlation. The supplied kernel fixes polarity and phase."""
    x, k = array64(values), array64(kernel)
    if x.ndim != 1 or not x.size or k.shape != x.shape:
        raise ValueError("Require one complete cycle and matching kernel")
    return irfft(rfft(x)*rfft(k).conj(), n=len(x))


def hadamard(observed, gate, *, background, evidence):
    """One stationary cyclic binary S-matrix, in slot order. Preserve the DC component."""
    y, b = _inputs(observed, background, evidence)
    g, n = array64(gate), len(y)
    if g.shape != y.shape or n < 3 or not np.isin(g, [0, 1]).all():
        raise ValueError("Require one measured binary gate value per slot")
    if observed.axis.quantity == "slot":
        x = observed.x
        if observed.axis.unit != "1" or np.any(x != np.trunc(x)) or np.any(np.diff(x) != 1):
            raise ValueError("Require consecutive integer slot indices")
    elif observed.axis.unit != "s" or uniform_step(observed.x) <= 0:
        raise ValueError("Require successive slots or a uniform increasing time axis")
    k = 2*g-1
    response = periodic_correlation(k, k)
    if abs(k.sum()) != 1 or not np.allclose(response[1:], -1., atol=1.e-9, rtol=0):
        raise ValueError("Not a complete cyclic Hadamard code")
    # On the zero-mean subspace the inverse is scaled correlation.
    x = 2*periodic_correlation(y-y.mean(), k)/(n+1)+y.mean()/g.sum()
    predicted = irfft(rfft(x)*rfft(g), n=n)+b
    gain = np.abs(rfft(g))
    return Recovery(observed, evidence, immutable(array64(x)), immutable(array64(predicted)), n,
                    real64(gain.max()/gain.min()))
