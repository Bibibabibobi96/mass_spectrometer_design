"""Explicit signal processing. Raw spectra and validity flags are never modified."""

from dataclasses import replace

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import savgol_filter, windows

from ...physics.quantities import Axis, array64, gap_exceeded, immutable, integer, real64, vector
from ...physics.spectra import BinnedSpectrum, CentroidSpectrum, SampledSpectrum
from .formation import complete, matched


def _spacing(s):
    complete(s)
    if not isinstance(s, SampledSpectrum) or len(s.x) < 2:
        raise ValueError("Require a complete sampled profile")
    dx = (s.x[-1]-s.x[0])/(len(s.x)-1)
    error = np.max(np.abs(np.diff(s.x)-dx))
    if error > 4*np.spacing(np.max(np.abs(s.x))):
        raise ValueError("Require uniform sample spacing")
    return dx


def frequency_spectrum(s, *, window, scaling, nfft=None):
    """Single-sided coherent amplitude or mean-square power per DFT bin, including DC."""
    dt = _spacing(s)
    if dt <= 0 or s.axis.quantity != "time" or s.axis.unit != "s" or s.measure not in ("sample", "mean"):
        raise ValueError("Require increasing time samples in seconds")
    n = len(s.x)
    size = n if nfft is None else integer(nfft)
    if size < n or window not in ("boxcar", "hann") or scaling not in ("amplitude", "power"):
        raise ValueError("Choose a supported window, scaling and length without truncation")
    w = windows.get_window(window, n)
    y = np.abs(rfft(s.values*w, n=size))
    if scaling == "amplitude":
        y /= w.sum()
    else:
        y = y**2/(size*(w @ w))
    y[1:(size+1)//2] *= 2
    constant = tuple((a, v) for a, v in s.coordinates if np.ndim(v) == 0)
    if len(constant) != len(s.coordinates) or np.ndim(s.exposure_s):
        raise ValueError("Check varying sample conditions before Fourier analysis")
    return SampledSpectrum(Axis("signal_frequency", "Hz", s.axis.target), rfftfreq(size, dt), y,
                           s.unit if scaling == "amplitude" else f"({s.unit})^2", scaling,
                           s.origins, s.condition, s.polarity, coordinates=constant,
                           processing=s.processing+(f"rfft {window} n={n} dt={dt} nfft={size} aperture={s.exposure_s}",))


def normalize(s, *, denominator, basis):
    """Supply the actual denominator, including for base peak or exposure normalization."""
    d = real64(denominator)
    if d <= 0 or not basis:
        raise ValueError("Identify a positive normalization reference")
    return replace(s, values=s.values/d, unit="relative",
                   processing=s.processing+(f"normalize {s.unit} by {basis} {d}",))


def resample(s, positions, *, max_gap):
    """Linear interpolation inside a measured span, never across an unresolved gap."""
    complete(s)
    if (not isinstance(s, SampledSpectrum) or s.measure in ("total", "power")
            or len(s.x) < 2 or np.ndim(s.exposure_s)):
        raise ValueError("Point samples with shared aperture required")
    if any(np.ndim(v) for _, v in s.coordinates):
        raise ValueError("Cannot implicitly interpolate auxiliary measurements")
    x = array64(positions)
    step = 1 if s.x[-1] > s.x[0] else -1
    a = s.x[::step]
    if x.ndim != 1 or np.any((x < a[0]) | (x > a[-1])) or np.any(step*np.diff(x) <= 0):
        raise ValueError("Stay on the observed scan branch")
    i = np.searchsorted(a, x)
    j = i[x != a[i]]
    if np.any(gap_exceeded(a[j-1], a[j], max_gap)):
        raise ValueError("Interpolation would span an unobserved interval")
    return replace(s, x=x, values=np.interp(x, a, s.values[::step]),
                   processing=s.processing+(f"linear interpolation gap={max_gap}",))


def smooth(s, *, points, order=None):
    """Moving average or Savitzky-Golay. Omit endpoints without a complete centered window."""
    _spacing(s)
    n = integer(points)
    if not 3 <= n <= len(s.x) or not n % 2 or s.measure in ("total", "power"):
        raise ValueError("Require an odd complete sample window")
    h = n//2
    if order is None:
        y = np.convolve(s.values, np.ones(n)/n, "valid")
    else:
        if not 0 <= integer(order) < n:
            raise ValueError("Invalid polynomial order")
        y = savgol_filter(s.values, n, order)[h:-h]
    return replace(s.section(h, len(s.x)-h), values=y,
                   processing=s.processing+(f"smooth points={n} order={order}",))


def sidebands(s, windows, *, linear=False):
    """Estimate a local baseline from explicit disjoint background intervals."""
    if isinstance(s, CentroidSpectrum):
        raise ValueError("A peak list omits background observations")
    intervals = tuple(vector(w, 2) for w in windows)
    x = s.positions
    use = np.zeros(x.shape, dtype=bool)
    for lo, hi in intervals:
        mask = (x >= lo) & (x < hi)
        if not mask.any() or (mask & use).any():
            raise ValueError("Require distinct populated sidebands")
        use |= mask
    if not use.any() or any(use[i].any() for _, i in s.flags):
        raise ValueError("Need valid background observations")
    y = array64(s.values[use])
    if not linear:
        return real64(y.mean())
    if len(intervals) < 2:
        raise ValueError("Use at least two sidebands for linear background")
    return immutable(array64(np.polynomial.Polynomial.fit(x[use], y, 1)(x)))


def net(s, background):
    """Subtract a scalar, a specified curve or an independently measured aligned blank."""
    if isinstance(s, CentroidSpectrum):
        raise ValueError("A peak list has no baseline")
    if isinstance(background, (SampledSpectrum, BinnedSpectrum)):
        b = background
        complete(b)
        if (not matched(s, b) or s.unit == "unknown" or not s.origins or not b.origins or set(s.origins) & set(b.origins)
                or not np.array_equal(s.exposure_s, b.exposure_s)):
            raise ValueError("Require an independent blank with aligned units, grid and exposure")
        background = b.values
    b = array64(background)
    if b.ndim and b.shape != s.values.shape:
        raise ValueError("Align the background with the measurements")
    return s.values-b


def noise_sigma(residuals, *, method):
    v = array64(residuals)
    if v.ndim != 1 or len(v) < 2:
        raise ValueError("Need background samples")
    if method == "sd":
        return real64(np.std(v, ddof=1))
    if method == "gaussian_mad":
        return real64(np.median(abs(v-np.median(v)))/.6744897501960817)
    raise ValueError("Specify a noise estimator")
