"""Nonrelativistic, instantaneous surface interactions in SI."""

from math import copysign, hypot, sqrt

import numpy as np

from .quantities import real64, vector


def _incident(velocity_m_s, normal):
    v = np.asarray(vector(velocity_m_s, 3))
    n = np.asarray(vector(normal, 3))
    length = hypot(*n)
    if not length:
        raise ValueError("界面法向不能为零")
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
        raise ValueError("沿面运动不能指定穿越侧")
    if delta_v == 0:
        return v
    work = 2*qm*np.sign(vn)*delta_v
    square = vn*vn - work
    if abs(square) <= 8*np.finfo(float).eps*(vn*vn + abs(work)):
        raise ArithmeticError("阶跃后法向速度无法与零区分，不能确定进入侧")
    if square < 0:
        raise ValueError("法向动能不足以穿越电势阶跃，须明确反射模型")
    return v + (copysign(sqrt(square), vn)-vn)*n
