"""Projected, geometric beam statistics in explicitly chosen local coordinates."""

from math import atan2, hypot, sqrt
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, integer, real64
from .population import Moments, _centered_moments, moments


class Twiss(NamedTuple):
    alpha: float
    beta_m: float
    gamma_per_m: float


class Projection(NamedTuple):
    emittance_m: float
    twiss: Twiss | None


def _projection(deviations, stats, i):
    section = slice(i, i+2)
    xx, cross, ss = stats.covariance[section, section][[0, 0, 1], [0, 1, 1]]
    if not xx or not ss:
        return Projection(0., None)
    # Singular values avoid subtracting two nearly equal variances at a linear focus.
    # Normalize each column before testing numerical rank, irrespective of its units.
    centered = deviations[:, section] / np.sqrt([xx, ss])
    major, minor = np.linalg.svd(centered, compute_uv=False)
    if minor <= 16*np.finfo(float).eps*major:
        return Projection(0., None)
    area = sqrt(xx)*sqrt(ss)*major*minor
    return Projection(float(area), Twiss(float(-cross/area), float(xx/area), float(ss/area)))


class Transverse(NamedTuple):
    """Columns x, dx/ds, y, dy/ds. Axes x and y remain fixed on reversal."""
    coordinates: np.ndarray
    statistics: Moments
    x: Projection
    y: Projection

    @property
    def angles_rad(self):
        return np.arctan(self.coordinates[:, 1::2])


def transverse(local_position_m, local_velocity_m_s, *, weights, direction, min_axial_speed_m_s):
    """s advances along direction × local z. Refuse grazing or reversed samples."""
    p, v = array64(local_position_m), array64(local_velocity_m_s)
    sign, limit = integer(direction), real64(min_axial_speed_m_s)
    if p.ndim != 2 or p.shape != v.shape or p.shape[1] != 3 or sign not in (-1, 1) or limit < 0:
        raise ValueError("Specify aligned local 3D states, direction and nonnegative axial speed threshold")
    axial = sign*v[:, 2]
    if np.any(axial <= limit):
        raise ValueError("Evaluate reverse, turning or grazing samples separately")
    x = np.empty((len(p), 4))
    x[:, ::2] = p[:, :2]
    x[:, 1::2] = v[:, :2]/axial[:, None]
    stats, deviations = _centered_moments(x, weights)
    return Transverse(immutable(x), stats, _projection(deviations, stats, 0), _projection(deviations, stats, 2))


class CircularMean(NamedTuple):
    angle_rad: float | None
    resultant: float


def circular_mean(phase_rad, *, weights):
    """The first circular moment. A vanishing resultant has no defined mean angle."""
    phase = array64(phase_rad)
    if phase.ndim != 1:
        raise ValueError("Phase must be one-dimensional")
    c, s = moments(np.column_stack((np.cos(phase), np.sin(phase))), weights=weights).mean
    length = min(1., hypot(c, s))
    return CircularMean(None if length <= 16*np.finfo(float).eps else atan2(s, c), length)
