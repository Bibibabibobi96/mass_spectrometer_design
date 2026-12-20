"""Transform specified unit samples. No hidden draws, filtering, frames or apparatus."""

import numpy as np

from ..physics.kinematics import thermal_sigma_m_s
from ..physics.quantities import array64, real64, vector


def _unit(u, dimensions=None):
    a = array64(u)
    if dimensions is not None and (a.ndim != 2 or a.shape[1] != dimensions):
        raise ValueError(f"Expected {dimensions} components per row")
    if np.any((a < 0) | (a > 1)):
        raise ValueError("Samples outside [0,1]")
    return a


def uniform(u, lower, upper):
    """Fixed, line, rectangle, box or time window, one coordinate per dimension."""
    lo, hi = array64(lower), array64(upper)
    points = _unit(u)
    if (lo.shape != hi.shape or lo.ndim > 1 or np.any(hi < lo)
            or (lo.ndim and points.shape[-1:] != lo.shape)):
        raise ValueError("Bounds or dimension mismatch")
    return lo + (hi-lo)*points


def normal(u, mean=0., sigma=1., *, lower=None, upper=None):
    """Inverse CDF, conditional on the specified interval. Never clip a Gaussian."""
    from scipy.special import ndtri

    points, center, width = _unit(u), real64(mean), real64(sigma)
    lo = -np.inf if lower is None else real64(lower)
    hi = np.inf if upper is None else real64(upper)
    if width <= 0 or hi <= lo:
        raise ValueError("Gaussian deviation and truncation width must be positive")
    if lower is None and upper is None:
        x = center + width*ndtri(points)
    else:
        from scipy.stats import truncnorm
        x = truncnorm.ppf(points, (lo-center)/width, (hi-center)/width, loc=center, scale=width)
    if not np.isfinite(x).all():
        raise ValueError("Unbounded Gaussian endpoint, sample open interval")
    return x


def discrete_indices(u, weights):
    """Map probabilities to whole rows. Empty bins never receive a boundary hit."""
    p, w = _unit(u), array64(weights)
    if w.ndim != 1 or not w.size or np.any(w < 0) or not w.max():
        raise ValueError("Discrete probabilities must be nonnegative with positive sum")
    cdf = np.cumsum(w/w.max())
    cdf /= cdf[-1]
    return np.searchsorted(cdf, np.minimum(p, np.nextafter(1., 0.)), side="right")


def tabulated(u, values, cumulative):
    """Quantiles of a continuous piecewise-linear CDF, including empty intervals."""
    x, p = array64(values), array64(cumulative)
    if (x.ndim != 1 or x.shape != p.shape or len(x) < 2 or p[0] != 0 or p[-1] != 1
            or np.any(np.diff(x) <= 0) or np.any(np.diff(p) < 0)):
        raise ValueError("Specify increasing coordinates and monotone cumulative probabilities from 0 to 1")
    q = _unit(u)
    i = np.maximum(1, np.searchsorted(p, q))
    return x[i-1] + (x[i]-x[i-1])*(q-p[i-1])/np.where(p[i] > p[i-1], p[i]-p[i-1], 1.)


def disk(u, radius_m, *, inner_m=0.):
    """Uniform area in local xy. Equal radii give a ring."""
    radial, angle = _unit(u, 2).T
    r, a = real64(radius_m), real64(inner_m)
    if not 0 <= a <= r:
        raise ValueError("Invalid annular radii")
    rho = np.sqrt(a*a + (r*r-a*a)*radial)
    phi = 2*np.pi*angle
    return np.column_stack((rho*np.cos(phi), rho*np.sin(phi)))


def cylinder(u, radius_m, length_m):
    """Uniform solid cylinder along local z, centered at the origin."""
    points, length = _unit(u, 3), real64(length_m)
    if length <= 0:
        raise ValueError("Cylinder length must be positive")
    return np.column_stack((disk(points[:, :2], radius_m), (points[:, 2]-.5)*length))


def directions(u, *, half_angle_rad=None, law="solid_angle"):
    """Local +z cone. Cosine emission on a hemisphere has CDF sin^2(theta)."""
    polar, azimuth = _unit(u, 2).T
    if half_angle_rad is None:
        half_angle_rad = np.pi/2 if law == "cosine" else np.pi
    angle = real64(half_angle_rad)
    if not 0 <= angle <= np.pi or law not in ("solid_angle", "cosine"):
        raise ValueError("Invalid cone half angle or directional law")
    if law == "cosine":
        if angle > np.pi/2:
            raise ValueError("Cosine emission requires outward hemisphere")
        radial = np.sin(angle)*np.sqrt(polar)
        z = np.sqrt(1.-radial**2)
    else:
        d = 2*np.sin(angle/2)**2*polar
        radial, z = np.sqrt(d*(2-d)), 1.-d
    phi = 2*np.pi*azimuth
    return np.column_stack((radial*np.cos(phi), radial*np.sin(phi), z))


def sphere(u, radius_m):
    """Uniform volume of a sphere."""
    points, r = _unit(u, 3), real64(radius_m)
    if r < 0:
        raise ValueError("Negative sphere radius")
    return directions(points[:, 1:]) * (r*np.cbrt(points[:, :1]))


def thermal_velocity(u, species, temperature_k, *, drift_m_s=(0., 0., 0.)):
    """Drifting Maxwellian cloud, not surface emission."""
    points = _unit(u, 3)
    sigma = thermal_sigma_m_s(species, temperature_k)
    velocity = normal(points)*sigma if sigma else np.zeros_like(points)
    return velocity + vector(drift_m_s, 3)


def correlated_normal(u, mean, covariance):
    """Joint Gaussian, allowing fixed coordinates and exact linear correlations."""
    center, cov = array64(mean), array64(covariance)
    if center.ndim != 1 or not center.size or cov.shape != (center.size, center.size):
        raise ValueError("Mean and covariance dimension mismatch")
    samples = _unit(u, len(center))
    if not np.allclose(cov, cov.T, atol=0, rtol=1e-13) or np.any(cov.diagonal() < 0):
        raise ValueError("Expected symmetric covariance with nonnegative variances")
    # Normalize first. Coordinates may mix seconds, metres and m/s.
    sigma = np.sqrt(cov.diagonal())
    if np.any(cov[sigma == 0] != 0):
        raise ValueError("Fixed variables require zero covariance")
    scale = np.where(sigma > 0, sigma, 1.)
    corr = cov / scale[:, None] / scale[None, :]
    values, axes = np.linalg.eigh(corr)
    if values.min() < -64*np.finfo(float).eps*len(center):
        raise ValueError("Covariance must be positive semidefinite")
    root = (axes*np.sqrt(np.maximum(values, 0))) @ axes.T
    return center + (normal(samples) @ root)*sigma
