"""Projected, geometric beam statistics in explicitly chosen local coordinates."""

from math import atan2, hypot, sqrt
from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, integer, real64
from .population import Moments, _centered_moments, bin_indices, moments, tally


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


def _factor(covariance, size):
    cov = array64(covariance)
    if cov.shape != (size, size) or np.any(cov.diagonal() <= 0):
        raise ValueError("Require a positive definite covariance on the stated axes")
    scales = np.sqrt(cov.diagonal())
    corr = cov/scales[:, None]/scales
    if not np.allclose(corr, corr.T, rtol=0., atol=32*np.finfo(float).eps):
        raise ValueError("Asymmetric covariance")
    corr = (corr+corr.T)/2
    if np.linalg.eigvalsh(corr)[0] <= size*np.finfo(float).eps:
        raise ValueError("Unresolved or degenerate covariance")
    return scales[:, None]*np.linalg.cholesky(corr)


class EllipseMatch(NamedTuple):
    center_distance_squared: float
    area_ratio: float
    bmag: float


def ellipse_match(mean, covariance, *, target_mean, target_covariance):
    """Compare two RMS ellipses on identical axes. No Gaussian or acceptance assumption."""
    x, y = map(array64, (mean, target_mean))
    if x.shape != (2,) or y.shape != (2,):
        raise ValueError("Two coordinates per center")
    ref = _factor(target_covariance, 2)
    delta = np.linalg.solve(ref, x-y)
    relative = np.linalg.solve(ref, _factor(covariance, 2))
    area = real64(relative[0, 0]*relative[1, 1])
    return EllipseMatch(real64(delta @ delta), area, real64(np.sum(relative**2)/(2*area)))


def eigenemittances(*, canonical_covariance):
    """RMS actions in ascending order for canonical (x, p_x, y, p_y) in SI."""
    lower = _factor(canonical_covariance, 4)
    # L^T J L is real skew symmetric, with each singular value repeated twice.
    cross = lower[::2].T @ lower[1::2]
    singular = np.linalg.svd(cross-cross.T, compute_uv=False)
    if singular[-1] <= 4*np.finfo(float).eps*singular[0]:
        raise ValueError("Unresolved canonical mode")
    return tuple(map(real64, singular.reshape(2, 2).mean(axis=1)[::-1]))


class Transverse(NamedTuple):
    """Columns x, dx/ds, y, dy/ds. Axes x and y remain fixed on reversal."""
    coordinates: np.ndarray
    statistics: Moments
    x: Projection
    y: Projection

    @property
    def angles_rad(self):
        return np.arctan(self.coordinates[:, 1::2])


def ray_coordinates(local_position_m, local_velocity_m_s, *, direction, min_axial_speed_m_s):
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
    return immutable(x)


def transverse(local_position_m, local_velocity_m_s, *, weights, direction, min_axial_speed_m_s):
    x = ray_coordinates(local_position_m, local_velocity_m_s, direction=direction,
                        min_axial_speed_m_s=min_axial_speed_m_s)
    stats, deviations = _centered_moments(x, weights)
    return Transverse(x, stats, _projection(deviations, stats, 0), _projection(deviations, stats, 2))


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


class LinearTrend(NamedTuple):
    slope: float
    residual_sigma: float


def linear_trend(coordinate, values, *, weights):
    """Weighted regression with intercept. A nonlinear trend also contributes to the residual."""
    x, y = map(array64, (coordinate, values))
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("Align two scalar observables")
    stats, deviations = _centered_moments(np.column_stack((x, y)), weights)
    if not stats.covariance[0, 0]:
        raise ValueError("No variation in the conditioning coordinate")
    k = real64(stats.covariance[0, 1]/stats.covariance[0, 0])
    return LinearTrend(k, real64(np.linalg.norm(deviations[:, 1] - k*deviations[:, 0])))


class ConditionalMoments(NamedTuple):
    cells: np.ndarray
    groups: tuple[Moments, ...]
    within: np.ndarray
    between: np.ndarray


def conditional_moments(values, *, given, edges, weights):
    """Positive-mass source cells. Explicit edges=None groups identical numeric coordinates."""
    x, y, w = map(array64, (given, values, weights))
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    total = tally(w).weight
    if not total or x.ndim != 2 or not x.size or len(x) != len(w) or y.ndim != 2 or len(y) != len(w):
        raise ValueError("Align observables, source coordinates, bin axes and weights")
    index = x if edges is None else np.column_stack([
        bin_indices(column, array64(edge)) for column, edge in zip(x.T, edges, strict=True)])
    cells, cell, counts = np.unique(index, axis=0, return_inverse=True, return_counts=True)
    # Subtract a common origin before computing group means on large clocks.
    origin = y[w.argmax()]
    groups, kept, centers = [], [], []
    for key, rows in zip(cells, np.split(cell.ravel().argsort(), counts.cumsum()[:-1]), strict=True):
        if not w[rows].any():
            continue
        stats = moments(y[rows]-origin, weights=w[rows])
        kept.append(key)
        centers.append(stats.mean)
        groups.append(stats._replace(mean=immutable(origin+stats.mean)))
    between = moments(np.stack(centers), weights=[g.sample.weight for g in groups]).covariance
    within = sum((g.sample.weight/total)*g.covariance for g in groups)
    return ConditionalMoments(immutable(np.stack(kept)), tuple(groups), immutable(within), between)
