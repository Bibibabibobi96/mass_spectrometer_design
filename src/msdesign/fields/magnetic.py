"""Static vacuum fields of prescribed, independently placed sources in SI."""

from dataclasses import dataclass
from functools import partial
from math import fsum, hypot, pi

from scipy.constants import mu_0
from scipy.special import ellipe, ellipkm1, hyp2f1

from ..geometry.placement import Placement
from ..geometry.shapes import RadialSurface
from ..physics.quantities import integer, real64
from .electric import UniformField
from .query import Region, sample_regions
from .response import GridDomain
from .samples import FieldSample, FieldStatus


@dataclass(frozen=True)
class _Static:
    regions: tuple[Region, ...]
    breaks_s = ()

    def sample(self, position_m, time_s):
        return sample_regions(self.regions, position_m, time_s)


def _sample(pose, local, point, time):
    value = local(*pose.local_position(point), pose.local_roundoff_m(point))
    if value is None:
        return FieldSample(FieldStatus.MISSING)
    return FieldSample(FieldStatus.VALID, magnetic_t=pose.vector(value))


def _source(placement, local, faces=()):
    if type(placement) is not Placement:
        raise ValueError("Specify a rigid magnetic source placement")
    return _Static((Region(faces, partial(_sample, placement, local)),))


def _loop(a, ampere_turns, x, y, z, error):
    rho = hypot(x, y)
    d, q = hypot(a-rho, z), hypot(a+rho, z)
    if d <= hypot(*error):
        return None
    # Biot-Savart for a circular filament. Keep the complementary parameter
    # directly near the wire, where 1-m can round to zero.
    p = (d/q)**2
    scale = mu_0*ampere_turns/(2*pi*q*p)
    if p < .5:
        k, e = ellipkm1(p), ellipe(1-p)
        radial = z/rho*((1+p)*e/2-p*k)
        axial = p*k+((a-rho)/q*((a+rho)/q)-(z/q)**2)*e
        return scale*radial*(x/rho), scale*radial*(y/rho), scale*axial
    # Integrate the cosine term by parts to avoid subtracting nearly equal
    # elliptic integrals near the axis and in the dipole limit.
    m = 4*(a/q)*(rho/q)
    c = 1.5*pi*hyp2f1(.5, 1.5, 3., m)
    scale *= (a/q)**2
    return (scale*c*(z/q)*(x/q), scale*c*(z/q)*(y/q),
            scale*(2*ellipe(m)-c*(rho/q)**2))


def circular_coil(radius_m, current_a, *, turns=1, placement=Placement()):
    """Coincident circular turns in local xy. Positive current circulates from +x to +y."""
    radius, turns = real64(radius_m), integer(turns)
    if radius <= 0 or turns < 1:
        raise ValueError("Specify positive coil radius and turn count")
    return _source(placement, partial(_loop, radius, real64(current_a)*turns))


def _segment(length, current, x, y, z, error):
    rho = hypot(x, y)
    lo, hi = z-length/2, z+length/2
    if rho <= hypot(*error[:2]) and abs(z)-length/2 <= error[2]:
        return None
    a, b = hypot(rho, lo), hypot(rho, hi)
    if lo <= 0 <= hi:
        factor = (hi/b-lo/a)/rho**2
    else:
        # Rationalized difference of direction cosines beyond either end.
        factor = length*(a+b)/(a*b*(a*b+rho**2+lo*hi))
    scale = mu_0*current/(4*pi)*factor
    return -scale*y, scale*x, 0.


def straight_wire(length_m, current_a, *, placement=Placement()):
    """Contribution of one filament from -length/2 to +length/2 on local z."""
    length = real64(length_m)
    if length <= 0:
        raise ValueError("Specify a positive wire length")
    return _source(placement, partial(_segment, length, real64(current_a)))


def _dipole(radius, magnetization, x, y, z, error):
    r = hypot(x, y, z)
    if not r:
        return None
    scale = mu_0*magnetization/3*(radius/r)**3
    return scale*3*(x/r)*(z/r), scale*3*(y/r)*(z/r), scale*(3*(z/r)**2-1)


def magnetized_sphere(radius_m, magnetization_a_m, *, placement=Placement()):
    """Exact exterior of a sphere with prescribed uniform magnetization along local z."""
    radius = real64(radius_m)
    face = RadialSurface("magnet", placement.translation_m, radius, inward=True)
    return _source(placement, partial(_dipole, radius, real64(magnetization_a_m)), (face,))


def _sum(regions, point, time):
    terms = []
    for region in regions:
        sample = region.sample(point, time)
        if sample.status != FieldStatus.VALID:
            return sample
        terms.append(sample.magnetic_t)
    return FieldSample(FieldStatus.VALID, magnetic_t=tuple(map(fsum, zip(*terms, strict=True))))


def superpose(*sources):
    """Add independent contributions only in their common domain, preserving map gaps."""
    if not sources or any(not (type(s) is _Static
                              or type(s) is GridDomain and s.magnetic_t is not None
                              or type(s) is UniformField and s.value.magnetic_t is not None)
                          for s in sources):
        raise ValueError("Specify static magnetic sources or magnetic maps")
    if len(sources) == 1:
        return sources[0]
    regions = tuple(s.regions[0] for s in sources)
    return _Static((Region(tuple(f for r in regions for f in r.faces), partial(_sum, regions),
                           tuple(s for r in regions for s in r.solids),
                           tuple(c for r in regions for c in r.cuts)),))
