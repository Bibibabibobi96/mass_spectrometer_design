"""Positive mass per absolute charge (kg/C) and observable axes. No particle truth labels."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from ...physics.quantities import Axis, array64, immutable, integer, physical_axes, real64, vector
from ...physics.spectra import MASS, BinnedSpectrum, CentroidSpectrum
from ..statistics import moments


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

    def inverse(self, mass_per_charge):
        mu = array64(mass_per_charge)
        if np.any(mu <= 0):
            raise ValueError("Positive mass per absolute charge required")
        return immutable(array64(self.zero_s + self.scale*np.sqrt(mu)))

    def mass_per_charge(self, time_s):
        dt = array64(time_s) - self.zero_s
        if np.any(dt <= 0):
            raise ValueError("Observation outside increasing branch")
        return immutable(array64((dt/self.scale)**2))

    def slope(self, time_s):
        return 2*np.sqrt(self.mass_per_charge(time_s))/self.scale

    def uncertainty(self, time_s, *, covariance):
        """Local standard uncertainty. Joint covariance order is (time, zero, scale)."""
        t, c = real64(time_s), array64(covariance)
        if c.shape != (3, 3) or not np.array_equal(c, c.T) or np.any(c.diagonal() < 0):
            raise ValueError("Expected a symmetric covariance for time and both parameters")
        d = np.sqrt(c.diagonal())
        if np.any(c[d == 0]):
            raise ValueError("Constant quantities have zero covariance")
        scales = np.where(d == 0, 1., d)
        eigen, basis = np.linalg.eigh(c/scales[:, None]/scales[None, :])
        if eigen[0] < -np.finfo(float).eps*3*eigen[-1]:
            raise ValueError("Indefinite covariance")
        gradient = self.slope(t)*np.array([1., -1., -(t-self.zero_s)/self.scale])
        return real64(np.linalg.norm((gradient*d @ basis)*np.sqrt(eigen.clip(min=0))))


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


@dataclass(frozen=True)
class Affine:
    offset: float
    scale: float

    def __post_init__(self):
        object.__setattr__(self, "offset", real64(self.offset))
        object.__setattr__(self, "scale", real64(self.scale))
        if not self.scale:
            raise ValueError("Flat calibration")

    @classmethod
    def fit(cls, positions, masses, *, weights):
        """Fit mass on position when errors are assigned to mass."""
        stats = moments(np.column_stack((array64(positions), array64(masses))), weights=weights)
        if stats.mean.shape != (2,) or not stats.covariance[0, 0] or np.any(array64(masses) <= 0):
            raise ValueError("Require distinct positions and positive references")
        b = stats.covariance[0, 1]/stats.covariance[0, 0]
        return cls(stats.mean[1]-b*stats.mean[0], b)

    def mass_per_charge(self, x):
        return array64(self.offset + self.scale*array64(x))

    def slope(self, x):
        return np.full_like(array64(x), self.scale)

    def inverse(self, mass):
        return array64((array64(mass)-self.offset)/self.scale)


@dataclass(frozen=True)
class Reciprocal:
    """A/f + B/f² on a specified positive frequency branch."""
    a: float
    b: float

    def __post_init__(self):
        object.__setattr__(self, "a", real64(self.a))
        object.__setattr__(self, "b", real64(self.b))

    def mass_per_charge(self, x):
        f = array64(x)
        if np.any(f <= 0):
            raise ValueError("Positive frequency required")
        return array64((self.a+self.b/f)/f)

    def slope(self, x):
        f = array64(x)
        return -(self.mass_per_charge(f)+self.b/f**2)/f


def _inside(values, bounds):
    x = array64(values)
    if np.any((x < bounds[0]) | (x > bounds[1])):
        raise ValueError("Outside calibration domain")
    return x


@dataclass(frozen=True, eq=False)
class Table:
    positions: np.ndarray
    masses: np.ndarray
    method: str

    def __post_init__(self):
        x, m = array64(self.positions), array64(self.masses)
        if (x.ndim != 1 or len(x) < 2 or x.shape != m.shape or np.any(np.diff(x) <= 0)
                or np.any(m <= 0) or not (np.all(np.diff(m) > 0) or np.all(np.diff(m) < 0))
                or self.method not in ("linear", "pchip")):
            raise ValueError("Require a strictly monotone positive linear or PCHIP table")
        object.__setattr__(self, "positions", immutable(x))
        object.__setattr__(self, "masses", immutable(m))
        if self.method == "pchip":
            object.__setattr__(self, "_curve", PchipInterpolator(x, m, extrapolate=False))

    def mass_per_charge(self, x):
        x = _inside(x, (self.positions[0], self.positions[-1]))
        if self.method == "linear":
            return np.interp(x, self.positions, self.masses)
        return self._curve(x)

    def slope(self, x):
        x = _inside(x, (self.positions[0], self.positions[-1]))
        if self.method == "pchip":
            return self._curve(x, 1)
        if np.any(np.isin(x, self.positions[1:-1])):
            raise ValueError("Specify a side at interior knots")
        i = np.maximum(0, np.searchsorted(self.positions, x)-1)
        return (np.diff(self.masses)/np.diff(self.positions))[i]


@dataclass(frozen=True)
class Reference:
    """Identity of a peak measurement and the assigned reference ion."""
    observation: str
    ion: str
    mass: float
    position: float
    method: str
    polarity: int

    def __post_init__(self):
        if (not all(isinstance(k, str) and k.strip() for k in (self.observation, self.ion, self.method))
                or real64(self.mass) <= 0 or integer(self.polarity) not in (-1, 1)):
            raise ValueError("Require identified ion, polarity, peak observation and position convention")
        object.__setattr__(self, "mass", real64(self.mass))
        object.__setattr__(self, "position", real64(self.position))


@dataclass(frozen=True)
class Calibration:
    """One usable branch. Evidence identifies the exact fit or supplied calibration."""
    relation: SquareLaw | Affine | Reciprocal | Table
    axis: Axis
    span: tuple[float, float]
    condition: str
    branch: str
    polarity: int
    method: str
    evidence: str
    used: tuple[str, ...] = ()
    valid_s: tuple[float, float] | None = None

    def __post_init__(self):
        physical_axes([self.axis])
        lo, hi = vector(self.span, 2)
        object.__setattr__(self, "span", (lo, hi))
        if (not lo < hi or integer(self.polarity) not in (-1, 1) or
                not all(isinstance(t, str) and t.strip() for t in
                        (self.condition, self.branch, self.method, self.evidence, *self.used))):
            raise ValueError("Identify branch, range, position convention and evidence")
        object.__setattr__(self, "used", tuple(self.used))
        if len(set(self.used)) != len(self.used):
            raise ValueError("Duplicate reference observation")
        if self.valid_s is not None:
            a, b = vector(self.valid_s, 2)
            if a >= b:
                raise ValueError("Invalid drift interval")
            object.__setattr__(self, "valid_s", (a, b))
        if type(self.relation) not in (Affine, SquareLaw, Reciprocal, Table):
            raise ValueError("Unsupported calibration law")
        if isinstance(self.relation, SquareLaw) and (self.axis.quantity, self.axis.unit) != ("flight_time", "s"):
            raise ValueError("Require a flight-time axis in seconds")
        if isinstance(self.relation, Reciprocal):
            if ((self.axis.quantity, self.axis.unit) != ("signal_frequency", "Hz")
                    or np.prod(np.sign(self.relation.slope([lo, hi]))) <= 0):
                raise ValueError("Require a monotone frequency branch")
        m = array64(self.relation.mass_per_charge([lo, hi]))
        if min(m) <= 0 or m[0] == m[1]:
            raise ValueError("Unresolved or nonpositive calibration")

    @classmethod
    def fit_time(cls, references, *, weights, axis, condition, branch, evidence):
        """Use the observed calibration range. Keep the exact inputs under the given evidence ID."""
        rows, w = tuple(references), array64(weights)
        if len(rows) < 2 or w.shape != (len(rows),) or np.any(w <= 0):
            raise ValueError("Require at least two references with positive fit weights")
        t = [r.position for r in rows]
        law = SquareLaw.fit([r.mass for r in rows], t, weights=w)
        fit = cls(law, axis, (min(t), max(t)), condition, branch, rows[0].polarity, rows[0].method,
                  evidence, tuple(r.observation for r in rows))
        fit.residuals_ppm(rows, independent=False)
        return fit

    def mass_per_charge(self, x):
        return self.relation.mass_per_charge(_inside(x, self.span))

    def inverse(self, mass):
        """Invert the very same interpolant, including for decreasing frequency axes."""
        r = self.relation
        m = _inside(mass, sorted(self.mass_per_charge(self.span)))
        if isinstance(r, (SquareLaw, Affine)):
            return r.inverse(m)
        if isinstance(r, Table) and r.method == "linear":
            step = 1 if r.masses[0] < r.masses[-1] else -1
            return np.interp(m, r.masses[::step], r.positions[::step])
        return np.array([brentq(lambda x: r.mass_per_charge(x)-v, *self.span,
                                xtol=np.nextafter(0., 1.)) for v in m.flat]).reshape(m.shape)

    def apply(self, spectrum, *, branch, acquired_s=None, position_method=None):
        if isinstance(spectrum, CentroidSpectrum) and self.method != position_method:
            raise ValueError("Check how the supplied peaks were located")
        if (spectrum.axis, spectrum.condition, spectrum.polarity, branch) != (
                self.axis, self.condition, self.polarity, self.branch):
            raise ValueError("Wrong axis, condition, polarity or path")
        if self.valid_s is not None and not self.valid_s[0] <= real64(acquired_s) < self.valid_s[1]:
            raise ValueError("Outside drift interval")
        x = self.mass_per_charge(spectrum.x)
        y = spectrum.values
        if isinstance(spectrum, BinnedSpectrum) and spectrum.measure == "density":
            y = y * np.abs(np.diff(spectrum.x)/np.diff(x))
        return replace(spectrum, axis=MASS, x=x, values=y,
                       processing=spectrum.processing+(f"calibration {self.evidence} {branch} {self.method}",))

    def residuals_ppm(self, references, *, independent):
        rows = tuple(references)
        if not rows or len(set(r.observation for r in rows)) != len(rows):
            raise ValueError("Require distinct peak observations")
        for r in rows:
            if (r.polarity, r.method) != (self.polarity, self.method):
                raise ValueError("Different polarity or peak convention")
            if independent and r.observation in self.used:
                raise ValueError("Reference already used for calibration")
        predicted = self.mass_per_charge([r.position for r in rows])
        known = array64([r.mass for r in rows])
        return immutable(1e6*(predicted-known)/known)

    def lock(self, reference, *, adjust, valid_s, evidence):
        """Explicit one-parameter TOF correction for a bounded acquisition interval."""
        self.residuals_ppm([reference], independent=True)
        r = self.relation
        if not isinstance(r, SquareLaw) or self.valid_s is not None:
            raise ValueError("Correct one fixed base time law")
        u = np.sqrt(reference.mass)
        if adjust == "zero":
            law = SquareLaw(reference.position-r.scale*u, r.scale)
        elif adjust == "scale":
            law = SquareLaw(r.zero_s, (reference.position-r.zero_s)/u)
        else:
            raise ValueError("Choose exactly one free parameter")
        if valid_s is None or evidence == self.evidence:
            raise ValueError("Identify the correction and its validity interval")
        return replace(self, relation=law, valid_s=valid_s, evidence=evidence,
                       used=self.used+(reference.observation,))
