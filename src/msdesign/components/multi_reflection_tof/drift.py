"""Slow drift energy and injection angle at a declared period ratio."""
from dataclasses import dataclass
from functools import cache
from math import atan, isfinite, sqrt

import numpy as np
from scipy.optimize import brentq

from ...physics.quantities import integer, real64


class OutsideBranch(ValueError):
    """A known physical exclusion, distinct from a broken numerical implementation."""


@dataclass(frozen=True)
class DriftSolution:
    status: str
    slow_energies_per_charge_v: tuple[float, ...]
    ratio_residuals: tuple[float, ...]
    unresolved_v: tuple[tuple[float, float], ...]
    rejected: tuple[tuple[float, float, str], ...]


def _positive(*values):
    numbers = tuple(map(real64, values))
    if not numbers or min(numbers) <= 0:
        raise ValueError("Require positive energies, lengths, shape factor, ratio and tolerances")
    return numbers


def injection_angle_rad(slow_energy_per_charge_v: float, axial_energy_per_charge_v: float) -> float:
    slow, axial = _positive(slow_energy_per_charge_v, axial_energy_per_charge_v)
    return atan(sqrt(slow/axial))


def period_ratio(axial_energy_v: float, slow_energy_v: float, *, width_m: float,
                 drift_length_m: float, kappa: float) -> float:
    """Ideal stripe-on ratio with axial width W=T0*vz/2 and shape factor kappa."""
    axial, slow, width, length, factor = _positive(axial_energy_v, slow_energy_v, width_m, drift_length_m, kappa)
    return factor * length / width * sqrt(axial/slow)


def ideal_slow_energy_v(axial_energy_v, *, width_m, drift_length_m, kappa, target_k):
    """Unique positive solution for a fixed shape and axial energy."""
    axial, width, length, factor, target = _positive(axial_energy_v, width_m, drift_length_m, kappa, target_k)
    return axial*(factor*length/(width*target))**2


def solve_slow_energy(period_ratio_at, search_nodes_v, *, target_k: float,
                      energy_tolerance_v: float, ratio_tolerance: float,
                      branch_directions=None) -> DriftSolution:
    """Search nodes and sign brackets. Only independently established continuous,
    strictly monotone intervals (+1 or -1) certify coverage. Use 0 for an unknown interval.
    Put known extrema at nodes. A small residual alone does not bracket a root.
    """
    nodes = _positive(*search_nodes_v)
    target_k, energy_tolerance_v, ratio_tolerance = _positive(target_k, energy_tolerance_v, ratio_tolerance)
    directions = ((0,)*(len(nodes)-1) if branch_directions is None
                  else tuple(map(integer, branch_directions)))
    if (len(nodes) < 2 or any(b <= a for a, b in zip(nodes, nodes[1:]))
            or len(directions) != len(nodes)-1 or any(d not in (-1, 0, 1) for d in directions)):
        raise ValueError("Specify increasing energy nodes and one direction per interval")

    @cache
    def residual(energy):
        return real64(period_ratio_at(energy)) - target_k

    roots, rejected, values, unresolved = [], [], [], []
    for node in nodes:
        try:
            value = residual(node)
        except OutsideBranch as exc:
            rejected.append((node, node, str(exc)))
            value = None
        values.append(value)
        if value == 0:
            roots.append(node)

    failed = False
    for i, direction in enumerate(directions):
        lo, hi = nodes[i:i+2]
        a, b = values[i:i+2]
        if a is None or b is None:
            unresolved.append((lo, hi))
            continue
        if direction and direction*(b-a) <= 0:
            raise ValueError("Endpoints contradict the declared strictly monotone branch")
        if a and b and (a < 0) != (b < 0):
            try:
                root, info = brentq(residual, lo, hi, xtol=energy_tolerance_v, full_output=True, disp=False)
                if info.converged and abs(residual(root)) <= ratio_tolerance:
                    roots.append(root)
                else:
                    failed = True
                    rejected.append((lo, hi, "unresolved_root"))
                    direction = 0
            except OutsideBranch as exc:
                rejected.append((lo, hi, str(exc)))
                direction = 0
        if not direction:
            unresolved.append((lo, hi))
    roots.sort()
    if rejected:
        status = "partial" if roots else ("numerical_failure" if failed else "unresolved")
    elif len(roots) > 1:
        status = "selection_required"
    elif unresolved:
        status = "candidate" if roots else "not_found"
    else:
        status = "unique" if roots else "no_root"
    return DriftSolution(status, tuple(roots), tuple(map(residual, roots)), tuple(unresolved), tuple(rejected))


@dataclass(frozen=True)
class StripeDrift:
    period_ratio: float
    slow_energy_per_charge_v: float
    injection_angle_rad: float


def stripe_drift(*, axial_energy_v: float, mirror_reduced_period_m_v: float,
                 entry_m: float, turn_m: float, widths_m, biases_v, quadrature_order=128):
    """Integrate slow return against the local fast period from hard-boundary action.

    Each width is the complete path length through physical bands sharing a
    bias. The bare-mirror reduced period is in m/sqrt(V). The apparent endpoint
    singularity is removed with y=turn-(turn-entry)*u**2.
    """
    from scipy.special import roots_legendre

    energy = axial_energy_v
    period = mirror_reduced_period_m_v
    width_functions = tuple(widths_m)
    biases = np.asarray(biases_v, dtype=float)
    if (not all(isfinite(x) for x in (energy, period, entry_m, turn_m))
            or min(energy, period) <= 0 or entry_m == turn_m
            or not len(width_functions) or biases.shape != (len(width_functions),)
            or not np.isfinite(biases).all() or np.any(biases >= energy)
            or type(quadrature_order) is not int or quadrature_order < 2):
        raise ValueError("invalid hard-boundary drift input")
    shifted = np.sqrt(energy - biases)
    free = sqrt(energy)
    action_factor = -2 * biases / (shifted + free)
    period_factor = 1 / shifted - 1 / free

    def widths(y):
        values = np.asarray([evaluate(y) for evaluate in width_functions])
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("stripe widths must be positive on the slow branch")
        return values

    end = widths(turn_m)
    slow_v = (widths(entry_m) - end) @ action_factor / period
    if slow_v <= 0:
        raise OutsideBranch("declared slow turn does not have positive turning energy")
    nodes, weights = roots_legendre(quadrature_order)
    u = (nodes + 1) / 2
    current = np.asarray([widths(turn_m - (turn_m - entry_m) * x * x) for x in u])
    remain = (current - end) @ action_factor / period
    local_period = period + current @ period_factor
    if np.any(remain <= 0) or np.any(local_period <= 0):
        raise OutsideBranch("fast-period integration left the physical branch")
    ratio = abs(turn_m - entry_m) * (weights @ (u / (local_period * np.sqrt(remain))))
    return StripeDrift(float(ratio), float(slow_v), injection_angle_rad(slow_v, energy))




@dataclass(frozen=True)
class StripeDriftCandidate:
    biases_v: tuple[float, ...]
    drift: StripeDrift


@dataclass(frozen=True)
class StripeDriftSelection:
    search: DriftSolution
    candidates: tuple[StripeDriftCandidate, ...]


def select_stripe_drift(*, axial_energy_v, mirror_reduced_period_m_v, entry_m, turn_m, widths_m,
                        bias_seed_v, slow_search_v, target_k, energy_tolerance_v,
                        ratio_tolerance, quadrature_order=128):
    """Solve slow energy at fixed axial energy and fixed normalized Stripe shape.

    Change the shared amplitude of both reduced action responses. The ratio of
    actions is fixed by the caller's shape branch. Recover the actual voltages
    from the action inverse before evaluating the fast period of each trial.
    """
    profiles = tuple(widths_m)
    biases = np.asarray(bias_seed_v, dtype=float)
    options = dict(axial_energy_v=axial_energy_v, mirror_reduced_period_m_v=mirror_reduced_period_m_v,
                   entry_m=entry_m, turn_m=turn_m, widths_m=profiles, quadrature_order=quadrature_order)
    seed = stripe_drift(**options, biases_v=biases)
    free = sqrt(axial_energy_v)
    seed_offset = -biases / (np.sqrt(axial_energy_v - biases) + free)

    @cache
    def evaluate(slow_energy):
        offset = seed_offset * (slow_energy / seed.slow_energy_per_charge_v)
        if np.any(free + offset <= 0):
            raise OutsideBranch("stripe action inverse leaves the transmitted branch")
        proposal = tuple(map(float, -offset * (2 * free + offset)))
        return StripeDriftCandidate(proposal, stripe_drift(**options, biases_v=proposal))

    solution = solve_slow_energy(lambda energy: evaluate(energy).drift.period_ratio,
                                 slow_search_v, target_k=target_k,
                                 energy_tolerance_v=energy_tolerance_v, ratio_tolerance=ratio_tolerance)
    return StripeDriftSelection(solution, tuple(map(evaluate, solution.slow_energies_per_charge_v)))
