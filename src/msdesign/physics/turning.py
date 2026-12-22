"""First return in a static 1-D field, with K/|q| in volts and outward distance in metres."""
from dataclasses import dataclass

import numpy as np

from .axial import inverse_speed, positive_root
from .quantities import array64, integer, real64


@dataclass(frozen=True)
class TurningLeg:
    distance_m: float
    opposing_gradient_v_m: float
    cell: int
    energy_margin_v: float
    reduced_action_m_sqrt_v: float
    period_series: tuple[float, ...]


def _integrals(h, left, right, curvature):
    # K(t) = (1-t)left^2 + t right^2 + curvature*h^2*t(1-t), 0 <= t <= 1.
    total = left + right
    x = curvature*(h/total)**2
    if np.any(x <= -1):
        raise ValueError("Unresolved interior barrier on the incident branch")
    arg = np.sqrt(abs(x))
    f = np.ones_like(x)
    for mask, fn in ((x > 0, np.arctan), (x < 0, np.arctanh)):
        f[mask] = fn(arg[mask])/arg[mask]
    # g=((1+x)f-1)/x has a removable singularity in a constant field.
    g = 2/3 + x*(-2/15 + x*(2/35 - x*2/63))
    np.divide((1+x)*f-1, x, out=g, where=abs(x) > 1e-4)
    action = .5*h*total*(1 + (1+x)*f + ((left-right)/total)**2*g)
    return float(np.sum(2*h*f/total)), float(np.sum(action))


def _product(a, b):
    return np.array([np.sum(a[:i+1]*b[i::-1], axis=0) for i in range(len(a))])


def _derivatives(h, c, a, b, order):
    # Differentiate complete cells with both endpoints fixed. Only the last
    # cell has a moving endpoint, so its derivative must be evaluated separately.
    def series(value, slope):
        result = np.zeros((order, len(value)))
        result[0] = value
        if order > 1:
            result[1] = slope
        return result

    roots = positive_root(series(c, 1.))
    left, right = roots[:, :-1], roots[:, 1:]
    total = left + right
    denominator = _product(total, total)
    denominator[0] += a[:-1]*h[:-1]**2
    prior = _product(total, inverse_speed(_product(_product(left, right), denominator)))
    disc = series(b[-1:]**2 + 4*a[-1:]*c[-1:], 4*a[-1:])
    last = b[-1]*inverse_speed(_product(roots[:, -1:], disc))[:, 0]
    return (last - prior @ h[:-1])/np.arange(1, order+1)


def turning_leg(distance_m, opposing_gradient_v_m, energy_v, *, order=0):
    """Outward samples start at zero. Gradient = -sign(q)*E_out, linearly interpolated.

    Reduced action includes the return. Taylor variable is the additive change
    in energy per absolute charge. Margin protects the turning cell, not hardware.
    """
    s, gradient = array64(distance_m), array64(opposing_gradient_v_m)
    energy, n = real64(energy_v), integer(order)
    if (s.ndim != 1 or len(s) < 2 or s[0] != 0 or np.any(np.diff(s) <= 0)
            or gradient.shape != s.shape or energy <= 0 or n < 0):
        raise ValueError("Specify increasing distance, gradient, positive energy and nonnegative order")
    h = np.diff(s)
    a, b = np.diff(gradient)/(2*h), gradient[:-1]
    potential = np.r_[0., np.cumsum((a*h+b)*h)]
    extremum = np.divide(-b, 2*a, out=h.copy(), where=a < 0)
    top = np.where((extremum > 0) & (extremum < h), extremum, h)
    heights = potential[:-1] + top*(b+a*top)
    roundoff = 8*np.finfo(float).eps*(energy+abs(potential[:-1])+top*(abs(b)+abs(a)*top))
    reachable = np.flatnonzero(heights >= energy-roundoff)
    if not len(reachable):
        raise ValueError("No accessible turning point in the supplied distance")
    i = int(reachable[0])
    c = energy - potential[:i+1]
    a, b = a[:i+1], b[:i+1]
    disc = b[-1]**2 + 4*a[-1]*c[-1]
    threshold = abs(heights[i]-energy) <= roundoff[i]
    if disc <= 0 or (threshold and a[-1] < 0 and extremum[i] <= h[i] and extremum[i] > 0):
        raise ValueError("A tangent or unresolved barrier has no certified finite return period")
    if threshold and (heights[i] < energy or i == len(h)-1):
        raise ValueError("Indeterminate turn at the edge of the supplied field")
    slope = np.sqrt(disc)
    root = 2*c[-1]/(b[-1]+slope) if b[-1] >= 0 else (slope-b[-1])/(2*a[-1])
    widths = np.r_[h[:i], root]
    margin = min(heights[i]-energy, energy-max(0., heights[:i].max(initial=0.)))
    if n and threshold:
        raise ValueError("Turn at a cell boundary has no certified two-sided expansion")
    period, action = _integrals(widths, np.sqrt(c), np.sqrt(np.r_[c[1:], 0.]), a)
    coeff = _derivatives(widths, c, a, b, n) if n else ()
    return TurningLeg(float(s[i]+root), float(slope), i, float(margin), action,
                      (period, *map(real64, coeff)))
