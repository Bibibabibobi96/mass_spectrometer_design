"""Nonrelativistic, instantaneous surface interactions in SI."""

from math import copysign, hypot, sqrt

import numpy as np

from .quantities import real64, vector


def _incident(velocity_m_s, normal):
    v = np.asarray(vector(velocity_m_s, 3))
    n = np.asarray(vector(normal, 3))
    length = hypot(*n)
    if not length:
        raise ValueError("Zero interface normal")
    n /= length
    return v, n, v @ n


def specular(velocity_m_s, normal):
    v, n, vn = _incident(velocity_m_s, normal)
    return v - 2*vn*n


def potential_step(velocity_m_s, normal, charge_to_mass_c_kg, delta_v):
    """Delta is potential on the positive side minus potential on the negative side."""
    v, n, vn = _incident(velocity_m_s, normal)
    qm, delta_v = real64(charge_to_mass_c_kg), real64(delta_v)
    if vn == 0:
        raise ValueError("Tangential motion has no crossing side")
    if delta_v == 0:
        return v
    work = 2*qm*np.sign(vn)*delta_v
    square = vn*vn - work
    if abs(square) <= 8*np.finfo(float).eps*(vn*vn + abs(work)):
        raise ArithmeticError("Cannot resolve post-step normal velocity or side")
    if square < 0:
        raise ValueError("Insufficient normal energy for potential step, specify reflection model")
    return v + (copysign(sqrt(square), vn)-vn)*n
