"""Inverse dimensions of regular rings of circular rods. All gaps are transverse."""

from math import asin, floor, pi, sin

from ...physics.quantities import integer, real64


def _sine(order):
    n = integer(order)
    if n < 2:
        raise ValueError("A rod array needs order >= 2")
    return sin(pi/(2*n))


def _dimensions(radius, gap):
    r, g = real64(radius), real64(gap)
    if r <= 0 or g < 0:
        raise ValueError("Require positive radius and nonnegative gap")
    return r, g


def gap_m(order, aperture_m, rod_radius_m):
    """Negative denotes intersection. Zero permits no physical isolation."""
    r, a = real64(aperture_m), real64(rod_radius_m)
    if min(r, a) <= 0:
        raise ValueError("Require positive radii")
    return 2*((r+a)*_sine(order)-a)


def rod_limit_m(order, aperture_m, *, gap_m, outer_radius_m=None):
    """Upper bound. If gap_m is zero the contact limit itself must be excluded."""
    r, g = _dimensions(aperture_m, gap_m)
    s = _sine(order)
    a = (r*s-g/2)/(1-s)
    if outer_radius_m is not None:
        a = min(a, (real64(outer_radius_m)-r)/2)
    if a <= 0:
        raise ValueError("No positive rod fits the specified gap and envelope")
    return a


def aperture_for_gap_m(order, rod_radius_m, gap_m):
    a, g = _dimensions(rod_radius_m, gap_m)
    return (a+g/2)/_sine(order)-a


def maximum_order(aperture_m, rod_radius_m, *, minimum_gap_m):
    a, g = _dimensions(rod_radius_m, minimum_gap_m)
    r = real64(aperture_m)
    if r <= 0 or gap_m(2, r, a) < g or gap_m(2, r, a) <= 0:
        raise ValueError("Even four rods do not fit")
    n = floor(pi/(2*asin((a+g/2)/(r+a))))
    for candidate in (n+1, n, n-1):
        gap = gap_m(candidate, r, a)
        if gap > 0 and gap >= g:
            return candidate
    raise ValueError("No feasible order")
