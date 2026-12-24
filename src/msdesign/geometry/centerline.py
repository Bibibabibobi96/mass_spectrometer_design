"""Arc length, local sections and projections on a specified geometric path."""

from dataclasses import dataclass
from functools import cached_property
from math import atan2, ceil, cos, floor, sin, tau

import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import BPoly, PPoly
from scipy.optimize import brentq

from ..physics.quantities import circle_direction, real64, vector
from .curves import Arc, BSplineCurve, Helix, Path, bezier_spans, polyline_m
from .placement import Placement, align, unit_vector


def _spans(path):
    # Work in normalized coordinates on each smooth interval, including repeated knots.
    for part in path.segments:
        if isinstance(part, (Arc, Helix)):
            yield part
        else:
            for controls in bezier_spans(part):
                points = np.asarray(controls)
                if points.shape[1] == 2:
                    points = np.pad(points, ((0, 0), (0, 1)))
                power = PPoly.from_bernstein_basis(BPoly(points[:, None, :], [0., 1.]))
                yield tuple(Polynomial(c) for c in power.c[::-1, 0].T)


def _circle(part):
    if isinstance(part, Arc):
        return np.array((*part.center_m, 0.)), part.start_rad, part.sweep_rad, 0.
    return np.zeros(3), 0., tau*part.handedness*part.turns, part.pitch_m*part.turns


def _jet(part, t):
    if isinstance(part, tuple):
        return np.array([[p.deriv(i)(t) for p in part] for i in range(3)])
    origin, start, sweep, rise = _circle(part)
    a = start + sweep*t
    x, y = part.radius_m*circle_direction(a)
    return (origin + (x, y, rise*t), np.array((-y*sweep, x*sweep, rise)),
            -sweep**2*np.array((x, y, 0.)))


def _tangent(part, t):
    _, v, a = _jet(part, t)
    speed = np.linalg.norm(v)
    if not speed:
        raise ValueError("Stationary curve parameter has no tangent")
    z = v/speed
    return z, (a - z*(z @ a))/speed, speed


def _distance(part, t):
    if not isinstance(part, tuple) or all(p.degree() <= 1 for p in part):
        return t*_tangent(part, 0.)[2]
    length, error = quad(lambda u: np.linalg.norm(_jet(part, u)[1]), 0., t, epsabs=0., epsrel=1e-11)
    if not length or error > 1e-10*length:
        raise ValueError("Unresolved span length")
    return length


def _roots(poly):
    return [float(r.real) for r in poly.roots() if np.isreal(r) and 0 < r.real < 1]


def _projection_parameters(part, point):
    if isinstance(part, tuple):
        return _roots(sum((p-q)*p.deriv() for p, q in zip(part, point, strict=True)))
    origin, start, sweep, rise = _circle(part)
    x, y, z = point-origin
    amplitude = part.radius_m*np.hypot(x, y)
    angle = start-atan2(y, x)
    if not amplitude:
        # A whole arc ties on its axis. Its interval endpoints already compete
        # with all other spans, one of which may actually be closer.
        return [z/rise] if rise else []
    # The distance derivative is sinusoidal plus linear. Split at every extremum.
    def slope(t):
        return amplitude*sweep*sin(angle+sweep*t) + rise*(rise*t-z)
    cuts = [0., 1.]
    ratio = rise**2/(amplitude*sweep**2)
    if ratio < 1:
        low, high = sorted((angle, angle+sweep))
        for phase in (np.arccos(-ratio), -np.arccos(-ratio)):
            for n in range(ceil((low-phase)/tau), floor((high-phase)/tau)+1):
                cuts.append((phase+n*tau-angle)/sweep)
    cuts.sort()
    return [brentq(slope, a, b, xtol=1e-15) for a, b in zip(cuts, cuts[1:])
            if slope(a) <= 0 <= slope(b)]


@dataclass(frozen=True)
class Centerline:
    """An oriented geometric datum. Planar paths lie in local XY, section +z is forward."""
    geometric_inputs_only = True

    path: Path

    @cached_property
    def _parts(self):
        parts = tuple(_spans(self.path))
        for part in parts:
            if isinstance(part, tuple):
                speed2 = sum(p.deriv()**2 for p in part)
                for t in (0., *_roots(speed2.deriv()), 1.):
                    _tangent(part, t)
        return parts

    @cached_property
    def _ends(self):
        return tuple(np.cumsum([0., *(_distance(p, 1.) for p in self._parts)]))

    @property
    def length_m(self):
        return self._ends[-1]

    @property
    def span_edges_m(self):
        """Arclengths at the endpoints of every analytic span, including spline knots."""
        return self._ends

    def _locate(self, s_m, side):
        s = real64(s_m)
        if not 0 <= s <= self.length_m or side not in ("left", "right"):
            raise ValueError("Specify path distance and left or right limit")
        i = min(max(np.searchsorted(self._ends, s, side)-1, 0), len(self._parts)-1)
        part = self._parts[i]
        t = (s-self._ends[i])/(self._ends[i+1]-self._ends[i])
        if 0 < t < 1 and isinstance(part, tuple) and any(p.degree() > 1 for p in part):
            t = brentq(lambda u: (_distance(part, u) if u else 0.)-(s-self._ends[i]), 0., 1., xtol=1e-15)
        return i, t

    def position_m(self, s_m):
        i, t = self._locate(s_m, "right")
        return _jet(self._parts[i], t)[0]

    def polyline_m(self, *, deflection_m):
        """Bounded chords in local XYZ for drawing or geometric coverage only."""
        p = polyline_m(self.path, deflection_m=deflection_m)
        return np.pad(p, ((0, 0), (0, 1))) if p.shape[1] == 2 else p

    def parameter_at(self, s_m, *, side):
        """Original segment index and parameter, including nonuniform spline knots."""
        i, t = self._locate(s_m, side)
        for j, part in enumerate(self.path.segments):
            edges = np.unique(part.knots) if isinstance(part, BSplineCurve) else part.parameter_range
            if i < len(edges)-1:
                return j, edges[i]+t*(edges[i+1]-edges[i])
            i -= len(edges)-1
        raise ArithmeticError("Unresolved span index")

    def tangent_curvature(self, s_m, *, side):
        i, t = self._locate(s_m, side)
        z, dz, speed = _tangent(self._parts[i], t)
        return z, np.linalg.norm(dz)/speed

    def frame(self, s_m, *, initial_x, roll_rad=0., start_m=0.):
        """Parallel transport from the right limit at start to the left limit at s."""
        start_m, s_m, roll_rad = map(real64, (start_m, s_m, roll_rad))
        first, lo = self._locate(start_m, "right")
        last, hi = self._locate(s_m, "left") if s_m != start_m else (first, lo)
        if s_m < start_m:
            raise ValueError("Section precedes its starting datum")
        x = np.array(unit_vector(initial_x))
        z = _tangent(self._parts[first], lo)[0]
        if abs(x @ z) > 1e-12:
            raise ValueError("Initial section x must be perpendicular to the tangent")
        for i in range(first, last+1):
            part = self._parts[i]
            a, b = (lo if i == first else 0.), (hi if i == last else 1.)
            if np.linalg.norm(_tangent(part, a)[0]-z) > 1e-12:
                raise ValueError("Restart the section at the corner with an explicit initial axis")
            if isinstance(part, (Arc, Helix)):
                # The co-rotating section spins about the tangent by z_z * d(angle).
                angle = _circle(part)[2]*(b-a)
                spin = angle*z[2]
                x = cos(spin)*x - sin(spin)*np.cross(z, x)
                x[:2] = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]]) @ x[:2]
            elif b > a and any(p.degree() > 1 for p in part):
                def transport(t, axis):
                    tangent, derivative, _ = _tangent(part, t)
                    return -tangent*(axis @ derivative)
                result = solve_ivp(transport, (a, b), x, method="DOP853", rtol=1e-11, atol=1e-13)
                if not result.success:
                    raise ValueError(result.message)
                x = result.y[:, -1]
            z = _tangent(part, b)[0]
            x = x - z*(x @ z)
            x /= np.linalg.norm(x)
        pose = Placement(np.column_stack((x, np.cross(z, x), z)), self.position_m(s_m))
        return align(Placement(), pose, roll_rad=roll_rad) if roll_rad else pose

    def project_m(self, point_m, *, interval_m):
        """Nearest station on a named interval. Reject equal-distance visits."""
        point = np.array(vector(point_m, 3))
        low, high = vector(interval_m, 2)
        if not 0 <= low < high <= self.length_m:
            raise ValueError("Specify a nonempty interval on the path")
        candidates = {low, high, *(s for s in self._ends if low < s < high)}
        for part, a, b in zip(self._parts, self._ends, self._ends[1:]):
            if a < high and b > low:
                for t in _projection_parameters(part, point):
                    if 0 < t < 1 and low < (s := a+_distance(part, t)) < high:
                        candidates.add(s)
        ranked = sorted((np.linalg.norm(self.position_m(s)-point), s) for s in candidates)
        distance, station = ranked[0]
        eps = 32*np.finfo(float).eps*max(self.length_m, np.linalg.norm(point))
        if any(d-distance <= eps and abs(s-station) > eps for d, s in ranked[1:]):
            raise ValueError("Ambiguous closest station, restrict the path interval")
        return station
