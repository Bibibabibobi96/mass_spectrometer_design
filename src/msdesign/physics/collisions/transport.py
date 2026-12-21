"""Independent homogeneous drift and diffusion references, no discrete events."""

from math import exp, expm1, sqrt

import numpy as np

from ..kinematics import BOLTZMANN_J_K, thermal_sigma_m_s
from ..quantities import real64, vector


def recoil_fraction(projectile, target, *, mean_cosine=0.):
    """Mean fractional kinetic loss to a stationary neutral in one elastic collision."""
    c = real64(mean_cosine)
    if target.charge_c or abs(c) > 1:
        raise ValueError("Specify a neutral target and a physical mean CM cosine")
    m, M = projectile.mass_kg, target.mass_kg
    return 2*(m/(m+M))*(M/(m+M))*(1-c)


def relaxation_energy_j(projectile, gas, *, initial_j, rate_s_inv, duration_s):
    """Isotropic elastic scattering at constant event rate, in the uniform gas frame."""
    k, rate, dt = map(real64, (initial_j, rate_s_inv, duration_s))
    if min(k, rate, dt) < 0 or (rate and not gas.density_m3):
        raise ValueError("Invalid kinetic energy, duration or collision rate in this bath")
    x = recoil_fraction(projectile, gas.species)*rate*dt
    return k*exp(-x) - 1.5*BOLTZMANN_J_K*gas.temperature_k*expm1(-x)


def drift_diffusion(velocity_m_s, acceleration_m_s2, duration_s, *, flow_m_s, drag_s_inv,
                    diffusion_m2_s, normal=None):
    """Exact constant-coefficient Langevin increment (dx, v). Supply two independent N(0,I) triples."""
    t, drag, D = map(real64, (duration_s, drag_s_inv, diffusion_m2_s))
    if drag <= 0 or t < 0 or D < 0 or (D > 0) != (normal is not None):
        raise ValueError("Specify positive damping, nonnegative duration and diffusion, two 3D normal samples only with diffusion")
    v, a, flow = (np.asarray(vector(x, 3)) for x in (velocity_m_s, acceleration_m_s2, flow_m_s))
    x = drag*t
    b = -expm1(-x)
    steady = flow+a/drag
    end = v+b*(steady-v)
    # x-b is second order near zero.
    delay = x-b if x > .001 else x*x*(.5+x*(-1/6+x*(1/24-x/120)))
    dx = v*(b/drag) + steady*(delay/drag)
    if normal is not None:
        z, w = (np.asarray(vector(row, 3)) for row in normal)
        if t:
            # Var(v), Cov(dx,v), conditional Var(dx | v). Same noise drives both.
            sv = sqrt(D*drag*(-expm1(-2*x)))
            shared = D*b*b/sv
            residual = (x-2*np.tanh(x/2) if x > .01 else x**3*(1/12-x*x/120+x**4*17/20160))
            end += sv*z
            dx += shared*z + sqrt(2*D*residual/drag)*w
    return dx, end


def thermal_diffusion_m2_s(projectile, temperature_k, drag_s_inv):
    """Low-field equilibrium relation D = kT/(m drag)."""
    drag = real64(drag_s_inv)
    if drag <= 0:
        raise ValueError("Damping must be positive")
    return thermal_sigma_m_s(projectile, temperature_k)**2/drag
