"""Target-specific diagnostics. Never drop unexpected modes or infer symmetry."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ...analysis.fields.harmonics import AngularSpectrum
from ...physics.quantities import immutable, integer, real64


@dataclass(frozen=True, eq=False)
class ModeRatios:
    spectrum: AngularSpectrum
    target_order: int
    reference_m: float
    amplification: np.ndarray
    amplitude_ratio: np.ndarray


def mode_ratios(spectrum, target_order, *, noise_v):
    """Measured ring only, including 3D sections. All orders relative to target amplitude."""
    k, noise = integer(target_order), real64(noise_v)
    amplitudes = spectrum.amplitude_v
    if noise < 0 or not 1 <= k <= len(amplitudes) or amplitudes[k-1] <= noise:
        raise ValueError("Target unresolved, use a measured unit response or report absolute coefficients")
    return ModeRatios(spectrum, k, spectrum.ring.radius_m, immutable(np.ones_like(amplitudes)),
                      immutable(amplitudes/amplitudes[k-1]))


def planar_ratios(spectra, target_order, *, reference_m, noise_v, coefficient_tolerance_v):
    """Explicit regular 2D hypothesis. Cross-check signed coefficients at distinct radii."""
    ref, tol = real64(reference_m), real64(coefficient_tolerance_v)
    rows = [mode_ratios(s, target_order, noise_v=noise_v) for s in spectra]
    if ref <= 0 or tol < 0 or len({row.reference_m for row in rows}) < 2:
        raise ValueError("Require a positive reference and at least two distinct radii")
    def context(s):
        return (s.condition, s.time_s, s.ring.center_m, s.ring.x_axis, s.ring.y_axis, len(s.sine_v))
    result, scaled = [], []
    for row in rows:
        s = row.spectrum
        if context(s) != context(rows[0].spectrum):
            raise ValueError("Incompatible conditions, centers, axes or orders")
        k = np.arange(1, len(s.sine_v)+1)
        with np.errstate(over="raise", invalid="raise", under="raise"):
            factor = (ref/row.reference_m)**(k-row.target_order)
            scaled.append(np.r_[s.mean_v, (s.cosine_v+1j*s.sine_v)*(ref/row.reference_m)**k])
            result.append(ModeRatios(s, row.target_order, ref, immutable(factor),
                                     immutable(factor*row.amplitude_ratio)))
    if any(np.any(abs(a-b) > tol) for a, b in combinations(scaled, 2)):
        raise ValueError("Radial law inconsistent with measured coefficients or precision")
    return tuple(result)
