"""Energy focus between specified equipotential external planes and a gridded mirror."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ....analysis.optics.focus import focus_lengths, require_balance
from ....physics.axial import energy_slowness
from ....physics.quantities import integer, real64, vector
from ..reflection import reflect, stage_response


def stage_lengths(species, *, energy_v, potentials_v, stages_m, drift_m, order):
    """Fixed voltage and total external drift. None marks each length to be determined."""
    stages, drift = tuple(stages_m), real64(drift_m)
    volts = vector(potentials_v, len(stages)+1)
    if drift < 0:
        raise ValueError("Negative physical drift")
    status, _, _, _, columns = stage_response(species, energy_v=energy_v, potentials_v=volts, order=order)
    if status != "return":
        raise ValueError("Length design requires an interior turn")
    return focus_lengths(columns, stages, fixed_time_s=drift*energy_slowness(species, energy_v, order=order))


def turn_voltage_v(mirror, species, *, energy_v, preceding_v, drift_m):
    """Solve the first-order constraint for the end of the intended turn stage."""
    mirror.require_linear_profile()
    w, length = real64(energy_v), real64(drift_m)
    prefix = np.array(tuple(map(real64, preceding_v)))
    k = len(prefix)
    if not species.charge_c or not 1 <= k <= len(mirror.stages_m) or w <= 0 or length < 0:
        raise ValueError("Specify a charged particle, approach potentials, energy and drift")
    charge_sign = np.sign(species.charge_c)
    u = charge_sign*(prefix-prefix[0])
    if max(u) >= w:
        raise ValueError("The particle cannot enter the requested stage")
    s = np.sqrt(w-u)
    # Negative derivative of the reduced time outside the turn stage.
    slope = length/(2*w**1.5) + np.sum(2*np.array(mirror.stages_m[:k-1]) /
                                        (s[:-1]*s[1:]*(s[:-1]+s[1:])))
    if slope == 0:
        raise ValueError("No opposing time slope for a finite turn field")
    rise = 2*mirror.stages_m[k-1]/(s[-1]*slope)
    if u[-1]+rise <= w:
        raise ValueError("Focus requires a turn at or beyond the stage end")
    end = real64(prefix[-1] + charge_sign*rise)
    # Recheck the representable voltages with the same threshold rule as the forward model.
    status, stage, _, _, terms = stage_response(
        species, energy_v=w, potentials_v=(*prefix, end), order=1)
    if status != "return" or stage != k:
        raise ArithmeticError("Voltage precision cannot separate the turn from a boundary")
    slopes = np.r_[length*energy_slowness(species, w, order=1)[1],
                   terms[1]*mirror.stages_m[:k]]
    require_balance(slopes)
    return end


def two_stage_voltages(mirror, species, *, energy_v, entrance_v, drift_m):
    """Second-order voltage design for two increasing barriers and a turn in stage two."""
    w, length, start = map(real64, (energy_v, drift_m, entrance_v))
    first, _ = vector(mirror.stages_m, 2)
    if not species.charge_c or w <= 0 or length <= 4*first:
        raise ValueError("No interior second-stage solution for this first-stage length")
    barrier = 2*w*(length+2*first)/(3*length)
    middle = start + np.sign(species.charge_c)*barrier
    require_balance((abs(middle-start), -barrier))
    end = turn_voltage_v(mirror, species, energy_v=w, preceding_v=(start, middle), drift_m=length)
    return start, float(middle), end


@dataclass(frozen=True)
class VoltageSearch:
    roots_v: tuple[float, ...]
    residuals_s_per_v: tuple[float, ...]
    unbracketed_v: tuple[tuple[float, float], ...]
    unresolved_v: tuple[tuple[float, float], ...]


def grid_voltages(mirror, species, *, energy_v, potentials_v, turn_stage, drift_m,
                  samples_v, tolerance_v, slope_tolerance_s_per_v):
    """Bracket first-order roots for one transmitted grid. All nodes must share the turn stage."""
    mirror.require_linear_profile()
    k = integer(turn_stage)
    volts = [None if v is None else real64(v) for v in potentials_v]
    if len(volts) != len(mirror.edges_m) or volts.count(None) != 1:
        raise ValueError("Mark one unknown grid voltage with None")
    g = volts.index(None)
    nodes = tuple(map(real64, samples_v))
    drift, tol, limit = map(real64, (drift_m, tolerance_v, slope_tolerance_s_per_v))
    if (not 0 < g < k < len(volts) or len(nodes) < 2 or min(np.diff(nodes)) <= 0
            or drift < 0 or tol <= 0 or limit < 0):
        raise ValueError("Specify increasing grid samples, tolerances and an interior grid before the turn")
    external = drift*energy_slowness(species, energy_v, order=1)[1]

    def slope(value):
        volts[g] = value
        visit = reflect(species, energy_v=energy_v, distance_m=mirror.edges_m, potential_v=volts, order=1)
        if visit.stage != k or visit.status != "return":
            raise ValueError("Voltage search would leave the specified turn branch")
        return float(external + visit.round_trip_s[1])

    values = tuple(map(slope, nodes))
    roots, missed, unresolved = {}, [], []
    for lo, hi, left, right in zip(nodes, nodes[1:], values, values[1:]):
        if left == 0 or right == 0:
            if left == 0:
                roots[lo] = left
            if right == 0:
                roots[hi] = right
        elif np.signbit(left) == np.signbit(right):
            missed.append((lo, hi))
        else:
            root, info = brentq(slope, lo, hi, xtol=tol, full_output=True, disp=False)
            error = slope(root)
            if info.converged and abs(error) <= limit:
                roots[root] = error
            else:
                unresolved.append((lo, hi))
    return VoltageSearch(tuple(roots), tuple(roots.values()), tuple(missed), tuple(unresolved))


@dataclass(frozen=True)
class TimingSample:
    energy_v: float
    status: str
    stage: int
    end_clearance_m: float | None
    delay_s: float | None
    same_branch: bool
    within_tolerance: bool


def timing_samples(mirror, species, *, potentials_v, nominal_v, energies_v, drift_m, tolerance_s):
    """Evaluate every requested energy on its own branch. Do not interpolate acceptance."""
    mirror.require_linear_profile()
    length, tolerance = real64(drift_m), real64(tolerance_s)
    volts = vector(potentials_v, len(mirror.edges_m))
    if length < 0 or tolerance < 0:
        raise ValueError("Specify nonnegative drift and time tolerance")

    def arrival(energy):
        visit = reflect(species, energy_v=energy, distance_m=mirror.edges_m, potential_v=volts, order=0)
        if visit.round_trip_s is None:
            return visit, None
        return visit, visit.round_trip_s[0] + length*energy_slowness(species, energy, order=0)[0]

    center, baseline = arrival(nominal_v)
    if center.status != "return":
        raise ValueError("Reference energy must turn inside a stage")
    result = []
    for energy in energies_v:
        visit, time = arrival(energy)
        delay = None if time is None else float(time-baseline)
        result.append(TimingSample(visit.energy_v, visit.status, visit.stage, visit.end_clearance_m,
                                   delay, visit.branch_v == center.branch_v,
                                   delay is not None and abs(delay) <= tolerance))
    return tuple(result)
