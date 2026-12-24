"""Peak candidates, window measurements and explicit models on observed data."""

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from ...measurement.spectra import BinnedSpectrum, CentroidSpectrum, SampledSpectrum
from ...physics.quantities import array64, gap_exceeded, immutable, real64, uniform_step
from ..curves import Peak, gaussian_fwhm, half_height
from .formation import complete
from .processing import net


def _profile(s):
    if isinstance(s, CentroidSpectrum):
        raise ValueError("Peak lists do not retain the profile")
    if len(s.values) < 3:
        raise ValueError("Need at least three samples")
    if isinstance(s, BinnedSpectrum) and s.measure != "density":
        try:
            uniform_step(s.x)
        except ValueError as error:
            raise ValueError("Resolve equal bins or convert totals to density before shape analysis") from error


def candidates(s, *, background, max_gap, height=None, prominence=None, separation=None):
    """Centers of local maxima in complete windows. Separation uses physical coordinates."""
    _profile(s)
    complete(s)
    x, y = s.positions, net(s, background)
    if np.any(gap_exceeded(np.minimum(x[1:], x[:-1]), np.maximum(x[1:], x[:-1]), max_gap)):
        raise ValueError("Select contiguous windows")
    indices, _ = find_peaks(y, height=None if height is None else real64(height),
                            prominence=None if prominence is None else real64(prominence))
    if separation is None:
        return immutable(indices)
    limit = real64(separation)
    if limit <= 0:
        raise ValueError("Require positive separation")
    keep = []
    for i in indices[np.argsort(-y[indices], kind="stable")]:
        if all(abs(x[i]-x[j]) >= limit for j in keep):
            keep.append(i)
    return immutable(np.asarray(sorted(keep), dtype=np.int64))


class Measurement(NamedTuple):
    apex: float | None
    height: float | None
    window_area: float | None
    centroid: float | None
    interpolated_apex: float | None
    half: Peak | None
    snr: float | None
    limits: tuple[str, ...]


def measure(s, *, background, max_gap, noise=None):
    """Measurement of the selected window. A clipped integral is only the observed integral."""
    if isinstance(s, CentroidSpectrum):
        raise ValueError("Only the reported positions and intensities are available")
    y, x = net(s, background), s.positions
    if not len(x):
        return Measurement(None, None, None, None, None, None, None, ("empty window",))
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    limits = [name for name, rows in s.flags if len(rows)]
    if not np.isfinite(y).all() or (isinstance(s, SampledSpectrum)
                                    and np.any(gap_exceeded(x[:-1], x[1:], max_gap))):
        limits.append("incomplete coverage")
    if any(reason != "clipped" for reason in limits):
        return Measurement(None, None, None, None, None, None, None, tuple(limits))
    offset = x[0]
    sums = isinstance(s, BinnedSpectrum) or s.measure in ("total", "power")
    if sums:
        w = y
        if s.measure == "density":
            w = y*np.diff(s.x if s.x[0] < s.x[-1] else s.x[::-1])
        area, first = w.sum(), w @ (x-offset)
    else:
        # Exact first moment of the same piecewise-linear signal used for integration.
        dx = np.diff(x)
        w = dx*(y[:-1]+y[1:])/2
        area = w.sum()
        first = w @ (x[:-1]-offset) + (dx*dx) @ (y[:-1]+2*y[1:])/6
    area = real64(area) if sums or len(x) > 1 else None
    if limits:
        return Measurement(None, None, area, None, None, None, None, tuple(limits))
    height = real64(y.max())
    center = real64(offset+first/area) if area and area > 0 and np.all(y >= 0) else None
    if center is None:
        limits.append("no positive distribution centroid")
    apex = interp = half = None
    try:
        _profile(s)
    except ValueError as error:
        return Measurement(None, None, area, center, None, None, None, (*limits, str(error)))
    if height > 0 and np.count_nonzero(y == height) == 1:
        i = int(np.argmax(y))
        apex = float(x[i])
        if 0 < i < len(x)-1:
            a, b = x[i-1]-apex, x[i+1]-apex
            left, right = (y[i-1]-height)/a, (y[i+1]-height)/b
            curvature = (right-left)/(b-a)
            vertex = .5*(a-left/curvature)
            if a <= vertex <= b:
                interp = real64(apex+vertex)
        else:
            limits.append("window maximum at boundary")
    try:
        half = half_height(x, y, background=0.)
        if np.count_nonzero(y >= half.level) < 2:
            limits.append("only one sample above half height")
            half = None
    except ValueError as error:
        limits.append(str(error))
    sigma = None if noise is None else real64(noise)
    if sigma is not None and sigma < 0:
        raise ValueError("Negative noise")
    if sigma == 0:
        limits.append("unresolved noise")
    snr = height/sigma if sigma and height > 0 else None
    return Measurement(apex, height, area, center, interp, half, snr, tuple(limits))


def pick(s, windows, *, position, background, max_gap):
    """Report sampled heights for explicit disjoint windows. Do not infer missing peaks."""
    if (not isinstance(s, SampledSpectrum) or position not in ("apex", "interpolated_apex", "centroid")
            or np.ndim(s.exposure_s) or any(np.ndim(v) for _, v in s.coordinates)):
        raise ValueError("Choose a position definition on one profile with fixed coordinates")
    base = real64(background)
    end, x, y, used = 0, [], [], []
    for left, right in windows:
        if left < end:
            raise ValueError("Overlapping or unordered peak windows")
        m = measure(s.section(left, right), background=base, max_gap=max_gap)
        location = getattr(m, position)
        if location is None or m.apex is None or m.apex in (s.x[left], s.x[right-1]):
            raise ValueError("Need an interior peak with the requested position")
        x.append(location)
        y.append(m.height)
        used.append((left, right))
        end = right
    step = f"sampled heights {position} baseline={base} gap={max_gap} windows={used}"
    return CentroidSpectrum(s.axis, x, y, s.unit, "height", s.origins, s.condition, s.polarity,
                            s.exposure_s, s.coordinates, processing=s.processing+(step,))


class GaussianFit(NamedTuple):
    centers: np.ndarray
    heights: np.ndarray
    fwhm: np.ndarray
    background: np.ndarray
    residuals: np.ndarray
    condition_number: float


def fit_gaussians(s, *, guesses, background, max_gap):
    """Fit one or two specified (position, height, sigma) peaks. No peak-count inference."""
    complete(s)
    if not isinstance(s, SampledSpectrum) or s.measure == "total":
        raise ValueError("Require sampled amplitudes")
    x = s.x
    if len(x) < 4 or np.any(gap_exceeded(np.minimum(x[1:], x[:-1]), np.maximum(x[1:], x[:-1]), max_gap)):
        raise ValueError("Incomplete fit window")
    g = array64(guesses).copy()
    if g.shape not in ((1, 3), (2, 3)) or np.any(g[:, 1:] <= 0):
        raise ValueError("Specify one or two positive Gaussian peaks")
    n = g.size
    mid, span = x.min()+np.ptp(x)/2, np.ptp(x)
    z = (x-mid)/span
    linear = isinstance(background, str) and background == "linear"
    y = s.values if linear else net(s, background)
    amp = real64(np.max(np.abs(y)))
    if not amp or len(y) <= n+2*linear:
        raise ValueError("Insufficient fit information")
    g[:, 0] = (g[:, 0]-mid)/span
    g[:, 1:] /= [amp, span]
    start = np.r_[g.ravel(), [0., 0.] if linear else []]
    lo = np.r_[np.tile([-.5, 0., np.finfo(float).eps], len(g)), [-np.inf]*2*linear]
    hi = np.r_[np.tile([.5, np.inf, np.inf], len(g)), [np.inf]*2*linear]

    def residual(p):
        model = sum(h*np.exp(-.5*((z-c)/width)**2) for c, h, width in p[:n].reshape(-1, 3))
        if linear:
            model += p[-2]+p[-1]*z
        return model-y/amp

    result = least_squares(residual, start, bounds=(lo, hi))
    if not result.success or result.active_mask.any() or np.linalg.matrix_rank(result.jac) < len(start):
        raise ValueError("Unresolved, bounded or singular peak fit")
    p = result.x
    c, h, sigma = p[:n].reshape(-1, 3).T
    order = np.argsort(c)
    base = amp*(p[-2]+p[-1]*z) if linear else s.values-y
    return GaussianFit(immutable(mid+c[order]*span), immutable(h[order]*amp),
                       immutable(np.array([gaussian_fwhm(v*span) for v in sigma[order]])),
                       immutable(base), immutable(-result.fun*amp), real64(np.linalg.cond(result.jac)))


def blank_probability(score, *, blank_maxima, independent_ids):
    """One predeclared search per exchangeable blank. Include ties in the upper tail."""
    b = array64(blank_maxima)
    ids = tuple(independent_ids)
    if not ids or b.shape != (len(ids),) or len(set(ids)) != len(ids):
        raise ValueError("Provide one maximum per independent blank")
    return (1 + np.count_nonzero(b >= real64(score))) / (1 + len(ids))
