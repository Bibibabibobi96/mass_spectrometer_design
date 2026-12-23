"""Local slopes on matched, continuous branches selected by the scientific owner."""

from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, integer, real64, vector


def implicit_slope(*, derivative_x, derivative_p, derivative_x_error=0.):
    """dx/dp for F(x,p)=0 on a proven smooth branch. Input partials use the same residual."""
    dx, error = real64(derivative_x), real64(derivative_x_error)
    if error < 0:
        raise ValueError("Negative derivative error bound")
    if abs(dx) <= error:
        raise ArithmeticError("Cannot establish a simple root within the derivative uncertainty")
    with np.errstate(over="raise"):
        return -array64(derivative_p)/dx


class Slopes(NamedTuple):
    coarse: np.ndarray
    fine: np.ndarray

    def odd_terms(self, steps):
        """One- and three-power coefficients if higher odd terms and noise are negligible."""
        h = array64(steps)
        if h.shape != (self.fine.shape[1],) or np.any(h <= 0):
            raise ValueError("One positive physical step per input")
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return (4*self.fine-self.coarse)/3, 4*(self.coarse-self.fine)/(3*h**2)


def central_slopes(*, steps, minus, plus, half_minus, half_plus):
    """Output rows × input columns. Each column varies only its declared input.

    The caller must establish the same branch at the baseline and all four probes.
    Return both estimates, without declaring convergence.
    """
    h = array64(steps)
    if h.ndim != 1 or not h.size or np.any(h/2 <= 0):
        raise ValueError("Each perturbation needs a resolvable positive step")

    def slope(a, b, scale):
        a, b = array64(a), array64(b)
        if a.ndim != 2 or a.shape != b.shape or a.shape[1] != len(h):
            raise ValueError("Difference matrix requires output rows and input columns")
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return immutable((b-a)*scale/h)

    coarse, fine = slope(minus, plus, .5), slope(half_minus, half_plus, 1.)
    if coarse.shape != fine.shape:
        raise ValueError("Both difference levels require matching outputs")
    return Slopes(coarse, fine)


class ResponseFit(NamedTuple):
    coefficients: np.ndarray
    residuals: np.ndarray
    scaled_condition: float


def fit_response(terms, values, *, weights):
    """Samples by row. Coefficients are output by term. Keep zero-weight residuals."""
    x, y, w = map(array64, (terms, values, weights))
    if (x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or len(x) != len(y)
            or w.shape != (len(x),) or np.any(w < 0) or not w.any()):
        raise ValueError("Align basis, responses and nonnegative weights with positive support")
    root = np.sqrt(w/w.max())[:, None]
    a = root*x
    scale = np.max(abs(a), axis=0)
    if np.any(scale == 0):
        raise ValueError("Unresolved response columns")
    beta, _, rank, singular = np.linalg.lstsq(a/scale, root*y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("Response terms are not independently resolved")
    beta /= scale[:, None]
    return ResponseFit(immutable(beta.T), immutable(y-x@beta), float(singular[0]/singular[-1]))


def power_terms(offsets, powers):
    """Evaluate the requested monomials, including an explicit intercept if wanted.

    Every row in powers holds one exponent per input. Coefficients already
    contain inverse factorials. Basis selection belongs to the physical model.
    """
    x = array64(offsets)
    terms = tuple(tuple(map(integer, row)) for row in powers)
    if (x.ndim != 2 or not x.size or not terms or len(set(terms)) != len(terms)
            or any(len(row) != x.shape[1] or min(row) < 0 for row in terms)):
        raise ValueError("Require distinct nonnegative powers aligned with input columns")
    with np.errstate(over="raise", invalid="raise"):
        return np.column_stack([np.prod(x**row, axis=1) for row in terms])


class FactorEffects(NamedTuple):
    first: np.ndarray
    second: np.ndarray
    interaction: np.ndarray


def factor_effects(*, baseline, first, second, both):
    """Two controlled changes on one scale. First and second are relative to the baseline."""
    a, b, c, d = map(array64, (baseline, first, second, both))
    if not a.shape == b.shape == c.shape == d.shape:
        raise ValueError("Match all four arms")
    with np.errstate(over="raise", invalid="raise"):
        return FactorEffects(*(immutable(np.asarray(x)) for x in (b-a, c-a, (d-c)-(b-a))))


def mixed_curvature(*, steps, minus_minus, minus_plus, plus_minus, plus_plus):
    """Mixed second derivative on one smooth branch. Repeat at half steps before interpreting."""
    h, k = vector(steps, 2)
    if min(h, k) <= 0:
        raise ValueError("Give two positive steps")
    effects = factor_effects(baseline=minus_minus, first=minus_plus, second=plus_minus, both=plus_plus)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        return immutable(np.asarray(effects.interaction*.25/h/k))
