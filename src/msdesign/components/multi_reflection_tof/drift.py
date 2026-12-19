"""Slow drift energy and injection angle at a declared period ratio."""
from dataclasses import dataclass
from functools import cache
from math import atan, isfinite, sqrt

import numpy as np
from scipy.optimize import brentq

from ...physics.quantities import real64


class OutsideBranch(ValueError):
    """A known physical exclusion, distinct from a broken numerical implementation."""


@dataclass(frozen=True)
class DriftSolution:
    status: str
    slow_energies_per_charge_v: tuple[float, ...]
    rejected: tuple[tuple[float, float, str], ...]


def injection_angle_rad(slow_energy_per_charge_v: float, axial_energy_per_charge_v: float) -> float:
    if min(slow_energy_per_charge_v, axial_energy_per_charge_v) <= 0 or not all(
            map(isfinite, (slow_energy_per_charge_v, axial_energy_per_charge_v))):
        raise ValueError("drift and axial energies must be finite and positive")
    return atan(sqrt(slow_energy_per_charge_v / axial_energy_per_charge_v))


def period_ratio(axial_energy_v: float, slow_energy_v: float, *, width_m: float,
                 drift_length_m: float, kappa: float) -> float:
    """Ideal stripe-on ratio with axial width W=T0*vz/2 and shape factor kappa."""
    if not all(isfinite(x) and x > 0 for x in (width_m, drift_length_m, kappa)):
        raise ValueError("invalid drift geometry or shape integral")
    return kappa * drift_length_m / width_m / (slow_energy_v / axial_energy_v) ** 0.5


def solve_slow_energy(period_ratio_at, search_nodes_v, *, target_k: float,
                      energy_tolerance_v: float, ratio_tolerance: float) -> DriftSolution:
    """Find roots on declared nodes and sign brackets of continuous branches.

    A pair of adjacent nodes may bracket one sign-changing root. For a known
    turning point or branch boundary include its energy in the search nodes.
    """
    nodes = tuple(map(real64, search_nodes_v))
    target_k, energy_tolerance_v, ratio_tolerance = map(real64, (target_k, energy_tolerance_v, ratio_tolerance))
    if (len(nodes) < 2 or any(b <= a for a, b in zip(nodes, nodes[1:]))
            or not all(isfinite(x) and x > 0 for x in
                       (*nodes, target_k, energy_tolerance_v, ratio_tolerance))):
        raise ValueError("invalid drift root-search specification")

    @cache
    def residual(energy):
        return real64(period_ratio_at(energy)) - target_k

    roots, rejected, values = [], [], []
    for node in nodes:
        try:
            value = residual(node)
        except OutsideBranch as exc:
            rejected.append((node, node, str(exc)))
            values.append(None)
            continue
        values.append(value)
        if abs(value) <= ratio_tolerance:
            roots.append(node)
    for lo, hi, a, b in zip(nodes, nodes[1:], values, values[1:]):
        if a is None or b is None or (a < 0) == (b < 0) or min(abs(a), abs(b)) <= ratio_tolerance:
            continue
        try:
            root, info = brentq(residual, lo, hi, xtol=energy_tolerance_v, full_output=True, disp=False)
            if info.converged and abs(residual(root)) <= ratio_tolerance:
                roots.append(root)
            else:
                rejected.append((lo, hi, "unresolved_root"))
        except OutsideBranch as exc:
            rejected.append((lo, hi, str(exc)))
    unique = tuple(sorted(set(roots)))
    status = {0: "no_root", 1: "selected"}.get(len(unique), "selection_required")
    if rejected:
        status = "partial" if unique else "constraint_conflict"
    return DriftSolution(status, unique, tuple(rejected))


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
    status: str
    candidates: tuple[StripeDriftCandidate, ...]
    rejected: tuple[tuple[float, float, str], ...]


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
    return StripeDriftSelection(solution.status,
                                tuple(evaluate(value) for value in solution.slow_energies_per_charge_v),
                                solution.rejected)
