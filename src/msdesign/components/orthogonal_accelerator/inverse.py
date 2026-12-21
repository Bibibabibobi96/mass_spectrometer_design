"""Static OA designs. Fixed field work excludes the kinetic energy at birth."""

from math import sqrt

import numpy as np
from scipy.optimize import brentq

from ...analysis.focus import focus_lengths
from ...physics.axial import inverse_speed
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


def two_gap_voltages(accelerator, species, *, birth_z_m, field_gain_v, exit_v, focus_m):
    """All strictly accelerating designs at rest for an assigned signed local position focus."""
    z, gain, end, target = map(real64, (birth_z_m, field_gain_v, exit_v, focus_m))
    start, grid, exit_z = vector(accelerator.edges_m, 3)
    if not start < z < grid or gain <= 0 or not species.charge_c:
        raise ValueError("Require positive field gain, charged species and birth inside first gap")
    s, d = grid-z, exit_z-grid
    if target == 0:
        r = (s + sqrt(s*s + 4*d*s))/(2*d)
        ratios = [r] if d > 2*s else []
    else:
        # D(r) has at most one stationary point in (0, 1). Scale by r^3 (1+r).
        def residual(r):
            return 2*s*(1+r) - 2*d*r*r - target*r**3*(1+r)

        cuts = [0., 1.]
        if d > 4*s:
            r = brentq(lambda x: d*x*x*(1+2*x)-3*s*(1+x)**2, 0., 1., xtol=1e-30)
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
        middle = end + np.sign(species.charge_c)*gain*(1-r*r)
        repeller = repeller_voltage_v(species, birth_fraction=(z-start)/(grid-start),
                                       downstream_v=(middle, end), field_gain_v=gain)
        if not 0 < r < 1 or middle in (end, repeller):
            raise ArithmeticError("Voltage precision cannot resolve this accelerating design")
        solutions.append((repeller, float(middle), end))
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
