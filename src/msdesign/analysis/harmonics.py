"""Angular voltage coefficients from complete rings, with their measurement frame."""

from dataclasses import dataclass, replace

import numpy as np

from ..physics.quantities import array64, immutable, integer, real64, vector
from .sensitivity import fit_response


@dataclass(frozen=True)
class Ring:
    center_m: tuple[float, float, float]
    radius_m: float
    count: int
    start_rad: float = 0.
    x_axis: tuple[float, float, float] = (1., 0., 0.)
    y_axis: tuple[float, float, float] = (0., 1., 0.)

    def __post_init__(self):
        for name in ("center_m", "x_axis", "y_axis"):
            object.__setattr__(self, name, vector(getattr(self, name), 3))
        axes = np.array([self.x_axis, self.y_axis])
        object.__setattr__(self, "radius_m", real64(self.radius_m))
        object.__setattr__(self, "start_rad", real64(self.start_rad))
        object.__setattr__(self, "count", integer(self.count))
        if (self.radius_m <= 0 or self.count < 3 or
                not np.allclose(axes @ axes.T, np.eye(2), rtol=0., atol=1e-12)):
            raise ValueError("Require positive radius, orthonormal axes and a complete ring")

    @classmethod
    def at(cls, section, *, count, radius_m=None, start_rad=0.):
        radius = section.radius_m if radius_m is None else radius_m
        pose = section.frame
        return cls(pose.translation_m, radius, count, start_rad, *pose.rotation.T[:2])

    @property
    def angles_rad(self):
        return self.start_rad + np.arange(self.count)*(2*np.pi/self.count)

    @property
    def positions_m(self):
        t = self.angles_rad[:,None]
        return self.center_m + self.radius_m*(np.cos(t)*self.x_axis + np.sin(t)*self.y_axis)


@dataclass(frozen=True, eq=False)
class AngularSpectrum:
    ring: Ring
    condition: str
    time_s: float
    mean_v: float
    cosine_v: np.ndarray  # indices 0 through k-1 correspond to orders 1 through k
    sine_v: np.ndarray

    @property
    def amplitude_v(self):
        return np.hypot(self.cosine_v, self.sine_v)

    def direction_rad(self, order, *, noise_v):
        k, noise = integer(order), real64(noise_v)
        if noise < 0 or not 1 <= k <= len(self.cosine_v):
            raise ValueError("Require a measured order and nonnegative noise floor")
        if self.amplitude_v[k-1] <= noise:
            return None
        return np.arctan2(self.sine_v[k-1], self.cosine_v[k-1])/k


def angular_harmonics(ring, potential_v, *, max_order, condition, time_s):
    """Samples in ring order, without the repeated endpoint. No radial continuation."""
    v, k = array64(potential_v), integer(max_order)
    if v.shape != (ring.count,) or not 0 < 2*k < ring.count:
        raise ValueError("Need one finite value per point and strictly more than 2K points")
    if type(condition) is not str or not condition.strip():
        raise ValueError("Identify the response or operating condition")
    mean = float(v.mean())
    modes = np.fft.rfft(v-mean)[1:k+1]*(2/ring.count)
    modes *= np.exp(-1j*ring.start_rad*np.arange(1, k+1))
    return AngularSpectrum(ring, condition, real64(time_s), mean, immutable(modes.real), immutable(-modes.imag))


def interleaved_spectra(ring, potential_v, *, count, max_order, condition, time_s):
    """Re-measure one dense ring on every disjoint angular offset of a coarser grid."""
    n, v = integer(count), array64(potential_v)
    if v.shape != (ring.count,) or not 3 <= n < ring.count or ring.count % n:
        raise ValueError("Coarse count must divide a complete, denser ring")
    stride = ring.count // n
    return tuple(angular_harmonics(replace(ring, count=n, start_rad=angle), v[i::stride],
                                   max_order=max_order, condition=condition, time_s=time_s)
                 for i, angle in enumerate(ring.angles_rad[:stride]))


def ring_spectra(rings, potential, *, max_order):
    """One row per ring. No assumption of equal radii, parallel axes or a radial law."""
    rings = tuple(rings)
    if (potential.quantity != "potential_v" or np.ndim(potential.time_s) or not rings
            or not np.array_equal(potential.positions_m, [r.positions_m for r in rings])):
        raise ValueError("Require the same ordered rings at one instant")
    return tuple(angular_harmonics(r, v, max_order=max_order, condition=potential.condition,
                                  time_s=potential.time_s)
                 for r, v in zip(rings, potential.values, strict=True))


@dataclass(frozen=True, eq=False)
class TemporalSpectrum:
    orders: tuple[int, ...]
    dc: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray
    residual: np.ndarray
    scaled_condition: float

    @property
    def rms_ac(self):
        return np.sqrt(np.sum(self.cosine**2+self.sine**2, axis=0)/2)


def temporal_harmonics(time_s, phase_rad, values, *, orders, weights=None):
    """A single uninterrupted window. Columns are arbitrary aligned channels, SI or derived."""
    t, phase, y = map(array64, (time_s, phase_rad, values))
    k = tuple(map(integer, orders))
    if (not k or min(k) < 1 or len(k) != len(set(k)) or t.ndim != 1
            or t.shape != phase.shape or t.shape != y.shape[:1] or len(t) <= 2*len(k)+1
            or np.any(np.diff(t) <= 0) or np.any(np.diff(phase) <= 0)
            or max(k)*np.max(np.diff(phase)) >= np.pi or phase[-1]-phase[0] < 2*np.pi):
        raise ValueError("Require resolved positive orders and at least one full, unwrapped cycle")
    theta = np.outer(phase, k)
    terms = np.column_stack((np.ones_like(t), np.cos(theta), np.sin(theta)))
    w = np.ones_like(t) if weights is None else array64(weights)
    if np.any(w <= 0):
        raise ValueError("Only positive sample weights in the resolved window")
    fit = fit_response(terms, y.reshape(len(t), -1), weights=w)
    if fit.scaled_condition >= 1/np.sqrt(np.finfo(float).eps):
        raise ValueError("Unresolved temporal modes")
    c = fit.coefficients.T.reshape((-1, *y.shape[1:]))
    return TemporalSpectrum(k, c[0], c[1:1+len(k)], c[1+len(k):], fit.residuals.reshape(y.shape),
                            fit.scaled_condition)
