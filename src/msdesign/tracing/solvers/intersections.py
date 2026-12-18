"""Intersections of one accepted DOP853 continuous step, open left, closed right."""

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import brentq

from ...geometry.shapes import CylindricalSide, normal_at


# Position has degree 7. A cylinder's squared radial equation has degree 14.
# Change basis on [-1, 1] instead of fitting powers of the experiment clock.
_NODES = np.cos(np.pi*np.arange(15)/14)
_INVERSE = {n: np.linalg.inv(cheb.chebvander(_NODES[::14//n], n)) for n in (7, 14)}
_EPS = np.finfo(float).eps


def _brackets(values, noise):
    """Split at every interior extremum, including turns between sampling nodes."""
    c = _INVERSE[len(values)-1] @ values
    if abs(c[0]) > np.sum(abs(c[1:])) + noise:
        return
    c = cheb.chebtrim(c, noise)
    if len(c) < 2:
        return
    extrema = cheb.chebroots(cheb.chebder(c))
    knots = [-1., *(r.real for r in extrema if not r.imag and -1 < r.real < 1), 1.]
    y = cheb.chebval(knots, c)
    y[0], y[-1] = values[-1], values[0]
    y[abs(y) <= noise] = 0.
    for i, a in enumerate(y[:-1]):
        b = y[i+1]
        if a*b < 0:
            yield knots[i], knots[i+1]
        elif a and not b and i+2 == len(y):
            yield 1., 1.


def intersections(surfaces, dense, lo, hi):
    """Find directed intersections with supporting surfaces before aperture selection."""
    if not surfaces:
        return
    def time(x):
        return lo + (hi-lo)*(.5 + .5*x)

    stride = 1 if any(isinstance(s, CylindricalSide) for s in surfaces) else 2
    path = dense(time(_NODES[::stride])).T
    for face in surfaces:
        if isinstance(face, CylindricalSide):
            radial = face.radial_m(path[:, :3])
            values = np.sum(radial*radial, axis=1) - face.base.radius_m**2
            scale = np.max(abs(values)) + face.base.radius_m**2
        else:
            points = path[::2//stride, :3]
            values = face.signed_distance_m(points)
            scale = np.max(np.abs(points) @ np.abs(face.normal)) + np.max(abs(values))
        for a, b in _brackets(values, 32*_EPS*scale):
            dt = hi if a == b else brentq(lambda t: face.signed_distance_m(dense(t)[:3]),
                                         time(a), time(b), xtol=np.nextafter(0., 1.))
            if dt <= lo:
                raise ArithmeticError("无法区分相邻交点，请细化积分步")
            y = dense(dt)
            n = normal_at(face, y[:3])
            vn = y[3:] @ n
            if abs(vn) <= 64*_EPS*np.max(abs(path[:, 3:] @ n)):
                continue  # tangency, including a turn exactly at the right endpoint
            y[:3] -= face.signed_distance_m(y[:3])*n
            yield dt, face, y, vn > 0
