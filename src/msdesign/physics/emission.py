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
    return Diode(j*exp(-barrier), scale*exp(.5*barrier)*distance(barrier, True), -vt*barrier)
