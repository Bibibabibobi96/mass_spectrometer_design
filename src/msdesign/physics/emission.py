"""Planar, steady, collisionless electron emission in SI. Currents are magnitudes."""
from dataclasses import dataclass
from math import exp, expm1, pi, sqrt

import numpy as np
from scipy.constants import epsilon_0
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erf, erfcx

from .kinematics import BOLTZMANN_J_K
from .quantities import array64, real64
from .species import ELECTRON_MASS_KG, ELEMENTARY_CHARGE_C


def thermionic_current_density(temperature_k, work_function_j, richardson_a_m2_k2):
    """Supply in A/m² before return, space charge or field lowering."""
    t = array64(temperature_k)
    w, a = map(real64, (work_function_j, richardson_a_m2_k2))
    if np.any(t <= 0) or min(w, a) <= 0:
        raise ValueError("Positive temperature, work function and Richardson coefficient required")
    return a*t**2*np.exp(-w/(BOLTZMANN_J_K*t))


def child_langmuir(gap_m, voltage_v):
    """Zero initial velocity, zero cathode field, planar saturation limit in A/m²."""
    d, v = real64(gap_m), real64(voltage_v)
    if min(d, v) <= 0:
        raise ValueError("Require positive gap and accelerating voltage")
    return 4*epsilon_0/9 * sqrt(2*ELEMENTARY_CHARGE_C/ELECTRON_MASS_KG)*v**1.5/d**2


def planar_transmission(temperature_k, minimum_v):
    """Thermal flux fraction across a 1D static barrier, potential relative to the cathode."""
    t, v = real64(temperature_k), real64(minimum_v)
    if t <= 0 or v > 0:
        raise ValueError("Require positive temperature and a nonpositive potential minimum")
    return exp(v*ELEMENTARY_CHARGE_C/(BOLTZMANN_J_K*t))


def sampled_barrier(distance_m, potential_v=None, *, normal_field_v_m=None):
    """Estimate (position, potential relative to cathode) for one resolved interior well."""
    if (potential_v is None) == (normal_field_v_m is None):
        raise ValueError("Choose potential or applied normal electric field")
    x = array64(distance_m)
    v = array64(potential_v if normal_field_v_m is None else normal_field_v_m)
    if x.ndim != 1 or len(x) < 3 or x[0] != 0 or np.any(np.diff(x) <= 0) or v.shape != x.shape:
        raise ValueError("Require aligned normal samples starting at the cathode")
    if normal_field_v_m is not None:
        # Linear interpolation of the actual force field, not differentiation of the potential.
        field = v
        i = int(np.argmax(field <= 0))
        if not i or field[-1] >= 0 or np.any(field[i+1:] >= 0):
            raise ValueError("Expected one interior retarding-to-accelerating transition")
        dx = (x[i]-x[i-1])*field[i-1]/(field[i-1]-field[i])
        drop = np.dot(np.diff(x[:i]), field[:i-1]+field[1:i]) + dx*field[i-1]
        return float(x[i-1]+dx), float(-drop/2)
    i = int(np.argmin(v))
    slopes = np.diff(v)/np.diff(x)
    if i == 0 or i == len(v)-1 or np.any(slopes[:i] >= 0) or np.any(slopes[i:] <= 0):
        raise ValueError("Expected one bracketed interior potential minimum")
    # Local quadratic in x-x[i]. Adjacent slopes are its derivatives at the midpoints.
    a = (slopes[i]-slopes[i-1])/(x[i+1]-x[i-1])
    dx = (x[i+1]-x[i]-slopes[i]/a)/2
    return float(x[i]+dx), float(v[i]-v[0]-a*dx**2)


@dataclass(frozen=True)
class Diode:
    transmitted_a_m2: float
    minimum_m: float
    minimum_v: float


def langmuir_fry(gap_m, voltage_v, temperature_k, emitted_a_m2):
    """Half-Maxwellian cathode flux. Solve the two branches about the potential minimum."""
    d, v, t, j = map(real64, (gap_m, voltage_v, temperature_k, emitted_a_m2))
    if min(d, v, t, j) <= 0:
        raise ValueError("Require positive gap, voltage, cathode temperature and emission")
    kt = BOLTZMANN_J_K*t
    vt = kt/ELEMENTARY_CHARGE_C
    scale = sqrt(epsilon_0*vt/(2*j)*sqrt(2*kt/(pi*ELECTRON_MASS_KG)))

    def distance(eta, returning):
        # Integrate in u=sqrt(eta) to remove the integrable cusp at the minimum.
        def integrand(u):
            if u < 1.e-4:
                sign = 1 if returning else -1
                return 2/sqrt(1 + sign*4*u/(3*sqrt(pi)) + .5*u*u)
            if returning:
                first = expm1(u*u) + exp(u*u)*erf(u) - 2*u/sqrt(pi)
            else:
                first = erfcx(u) - 1 + 2*u/sqrt(pi)
            return 2*u/sqrt(first)
        return quad(integrand, 0., sqrt(eta), epsabs=1e-12, epsrel=1e-11)[0]

    def error(barrier):
        length = distance(barrier, True) + distance(barrier + v/vt, False)
        return scale*exp(.5*barrier)*length - d

    if error(0.) >= 0:
        return Diode(j, 0., 0.)
    upper = 1.
    while error(upper) < 0:
        upper *= 2
        if upper > 512:
            raise ArithmeticError("Barrier exceeds numerical range")
    barrier = brentq(error, 0., upper)
    minimum = -vt*barrier
    return Diode(j*planar_transmission(t, minimum), scale*exp(.5*barrier)*distance(barrier, True), minimum)
