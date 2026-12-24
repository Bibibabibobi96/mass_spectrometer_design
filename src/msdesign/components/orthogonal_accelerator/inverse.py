"""Static OA designs. Fixed field work excludes the kinetic energy at birth."""

from math import sqrt

import numpy as np
from scipy.optimize import brentq

from ...analysis.optics.focus import focus_lengths, require_balance
from ...physics.axial import inverse_speed, speed_scale
from ...physics.quantities import integer, real64, vector
from .acceleration import axial_accelerator
from .focusing import static_exit


def repeller_voltage_v(species, *, birth_fraction, downstream_v, field_gain_v):
    """Fraction measured from the repeller. Downstream starts at the first grid."""
    fraction, gain = real64(birth_fraction), real64(field_gain_v)
    downstream = tuple(map(real64, downstream_v))
    if not species.charge_c or not 0 < fraction < 1 or not downstream:
        raise ValueError("Require a charged species, a first-gap birth and downstream voltages")
    birth = downstream[-1] + np.sign(species.charge_c)*gain
    return real64(downstream[0] + (birth-downstream[0])/(1-fraction))


def two_gap_voltages(accelerator, species, *, birth_z_m, birth_vz_m_s, exit_energy_v, exit_v, focus_m):
    """All strictly accelerating designs at fixed initial velocity and final axial energy."""
    z, v, w, end, target = map(real64, (birth_z_m, birth_vz_m_s, exit_energy_v, exit_v, focus_m))
    start, grid, exit_z = vector(accelerator.edges_m, 3)
    initial = (v/speed_scale(species))**2
    if not start < z < grid or w <= initial:
        raise ValueError("Require positive field gain and birth inside first gap")
    s, d, y = grid-z, exit_z-grid, initial/w
    lower = sqrt(y*(grid-start)/(z-start)) if v < 0 else sqrt(y)
    if lower >= 1:
        return ()
    if target == 0:
        r = (s + sqrt(s*s + 4*d*(s+d*y)))/(2*d)
        ratios = [r] if lower < r < 1 else []
    else:
        def residual(r):
            return 2*s*(1+r) - (r*r-y)*(2*d + target*r*(1+r))

        # D has at most one stationary point above the initial speed ratio.
        def stationary(r):
            term = (r*r-y)**2/(3*r*r-y) if r else 0.
            return d*(1+2*r)*term - s*(1+r)**2

        cuts = [lower, 1.]
        if stationary(lower) < 0 < stationary(1.):
            r = brentq(stationary, lower, 1., xtol=1e-30)
            cuts.insert(1, r)
        ratios = []
        if len(cuts) == 3 and abs(residual(r)) <= 16*np.finfo(float).eps*(s+d*r*r):
            ratios.append(r)
        else:
            for lo, hi in zip(cuts, cuts[1:]):
                if residual(lo)*residual(hi) < 0:
                    ratios.append(brentq(residual, lo, hi, xtol=1e-30))
    solutions = []
    for r in ratios:
        middle = end + np.sign(species.charge_c)*w*(1-r*r)
        repeller = repeller_voltage_v(species, birth_fraction=(z-start)/(grid-start),
                                       downstream_v=(middle, end), field_gain_v=w-initial)
        if not lower < r < 1 or middle in (end, repeller):
            raise ArithmeticError("Voltage precision cannot resolve this accelerating design")
        candidate = (repeller, float(middle), end)
        check = static_exit(accelerator, species, potentials_v=candidate, birth_z_m=z, birth_vz_m_s=v,
                            birth_time_s=0., variable="position", order=1)
        slopes = np.r_[check.gap_times_s[1], target*inverse_speed(check.speed_m_s)[1]]
        require_balance(slopes)
        require_balance((check.axial_energy_v[0], -w))
        solutions.append(candidate)
    return tuple(solutions)


def gap_lengths(species, *, gaps_m, potentials_v, birth_fraction, birth_vz_m_s, drift_m, order):
    """Position focusing under a fractional birth displacement, at fixed voltages and velocity."""
    gaps = tuple(gaps_m)
    fraction, drift = real64(birth_fraction), real64(drift_m)
    if not 0 < fraction < 1 or drift < 0 or integer(order) < 1:
        raise ValueError("Require first-gap birth, nonnegative drift and positive order")
    # Unit gaps give each time per metre. The variable is now fractional position in gap one.
    reference = axial_accelerator(edges_m=np.arange(len(gaps)+1))
    result = static_exit(reference, species, potentials_v=potentials_v, birth_z_m=fraction,
                         birth_vz_m_s=birth_vz_m_s, birth_time_s=0., variable="position", order=order)
    return focus_lengths(result.gap_times_s, gaps,
                         fixed_time_s=drift*inverse_speed(result.speed_m_s))
