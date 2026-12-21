"""Positive mass per absolute charge (kg/C) and observable axes. No particle truth labels."""

from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, immutable, real64, vector
from .population import moments


def equivalent_resolution(*, value, slope, width):
    """Narrow-peak approximation for a differentiable local calibration, including the identity."""
    value, slope, width = map(real64, (value, slope, width))
    if min(value, width) <= 0 or slope == 0:
        raise ValueError("Require positive value and width and a nonzero local slope")
    return real64(value / abs(slope) / width)


@dataclass(frozen=True)
class SquareLaw:
    """One increasing calibration branch t = zero + scale * sqrt(m/|q|)."""

    zero_s: float
    scale: float

    def __post_init__(self):
        object.__setattr__(self, "zero_s", real64(self.zero_s))
        object.__setattr__(self, "scale", real64(self.scale))
        if self.scale <= 0:
            raise ValueError("Require an increasing calibration branch")

    @classmethod
    def fit(cls, mass_per_charge, time_s, *, weights):
        """Weighted regression of time on sqrt(m/|q|). Weights belong to calibration points."""
        mu, t = map(array64, (mass_per_charge, time_s))
        if mu.ndim != 1 or mu.shape != t.shape or np.any(mu <= 0):
            raise ValueError("Align positive mass per charge with measured times")
        stats = moments(np.column_stack((np.sqrt(mu), t)), weights=weights)
        if not stats.covariance[0, 0]:
            raise ValueError("Calibration requires distinct masses per charge")
        scale = stats.covariance[0, 1]/stats.covariance[0, 0]
        return cls(stats.mean[1] - scale*stats.mean[0], scale)

    def time_s(self, mass_per_charge):
        mu = array64(mass_per_charge)
        if np.any(mu <= 0):
            raise ValueError("Positive mass per absolute charge required")
        return immutable(array64(self.zero_s + self.scale*np.sqrt(mu)))

    def mass_per_charge(self, time_s):
        dt = array64(time_s) - self.zero_s
        if np.any(dt <= 0):
            raise ValueError("Observation outside increasing branch")
        return immutable(array64((dt/self.scale)**2))


def possible_origins(time_s, *, windows_s):
    """All compatible labels per detection. Closed bounds include timing uncertainty."""
    times = array64(time_s)
    if times.ndim != 1 or not windows_s:
        raise ValueError("Specify a time vector and labelled intervals")
    candidates = [[] for _ in times]
    for label, interval in windows_s.items():
        first, last = vector(interval, 2)
        if first > last:
            raise ValueError("Reversed candidate interval")
        for i in np.flatnonzero((times >= first) & (times <= last)):
            candidates[i].append(label)
    return tuple(map(tuple, candidates))
