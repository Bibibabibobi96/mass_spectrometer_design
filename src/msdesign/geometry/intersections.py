"""Directed intersections of polynomial paths with bounded or supporting surfaces."""

from functools import lru_cache

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.optimize import brentq

from ..physics.quantities import integer
from .shapes import ObservationPlane, RoundSide, TorusSide, normal_at, normal_component


_EPS = np.finfo(float).eps


@lru_cache
def _basis(degree):
    """Transform at extrema on [-1, 1], independent of the curve parameter scale."""
    nodes = np.cos(np.pi*np.arange(degree+1)/degree)
    return nodes, np.linalg.inv(cheb.chebvander(nodes, degree))


def _brackets(values, noise):
    """Split at every interior extremum, including turns between sampling nodes."""
    c = _basis(len(values)-1)[1] @ values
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


def polynomial_crossings(surfaces, curve, lo, hi, *, degree):
    """Crossings on (lo, hi] before aperture selection. Tangencies are excluded.

    For scalar or vector parameters, curve returns positions and forward tangents
    with xyz on the last axis. Order and trim candidate surfaces at the caller.
    """
    if not surfaces:
        return
    degree = integer(degree)
    if degree <= 0 or hi <= lo:
        raise ValueError("Specify a positive degree and increasing parameter interval")

    def parameter(x):
        return lo + (hi-lo)*(.5 + .5*x)

    factor = max(4 if isinstance(s, TorusSide) else 1 if isinstance(s, ObservationPlane) else 2
                 for s in surfaces)
    path, tangents = curve(parameter(_basis(factor*degree)[0]))
    for face in surfaces:
        if isinstance(face, TorusSide):
            x, y, z = face.pose.local_position(path).T
            rho = np.hypot(x, y)
            # The conjugate factor stays positive when R > a. Their product
            # is polynomial even though either meridian residual alone is not.
            inner = (rho-face.major_m)**2 + z*z
            outer = (rho+face.major_m)**2 + z*z
            values = (inner-face.radius_m**2)*(outer-face.radius_m**2)
            scale = np.max((inner+face.radius_m**2)*outer)
        elif not isinstance(face, ObservationPlane):
            points = path[::factor//2]
            radial = face.radial_m(points)
            radius = face.radius_m(points) if isinstance(face, RoundSide) else face.radius_m
            values = np.sum(radial*radial, axis=1) - radius**2
            scale = np.max(abs(values)) + np.max(radius**2)
        else:
            points = path[::factor]
            values = face.signed_distance_m(points)
            i = face.coordinate_axis
            span = (np.abs(points) @ np.abs(face.normal) if i is None else abs(points[:, i]*face.normal[i]))
            scale = np.max(span) + np.max(abs(values))
        for a, b in _brackets(values, 32*_EPS*scale):
            u = hi if a == b else brentq(lambda u: face.signed_distance_m(curve(u)[0]),
                                          parameter(a), parameter(b), xtol=np.nextafter(0., 1.))
            if u <= lo:
                raise ArithmeticError("Cannot resolve adjacent intersections, shorten the segment")
            point, tangent = curve(u)
            if isinstance(face, RoundSide) and not face.in_aperture(point):
                continue
            n = normal_at(face, point)
            vn = normal_component(tangent, n)
            if abs(vn) <= 64*_EPS*np.max(abs(tangents @ n)):
                continue
            yield u, face, point-face.signed_distance_m(point)*n, tangent, vn > 0
