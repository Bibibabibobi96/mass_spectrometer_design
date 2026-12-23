"""Measured gun outcomes on the complete intended population."""
import numpy as np

from ...analysis.statistics import tally
from ...physics.quantities import array64, vector
from ...physics.species import ELEMENTARY_CHARGE_C, electron
from ...tracing.terminal import boundary_key, checked_ends


def destinations(release, ends, *, emitter, collector, active_ids, unreleased_ids=()):
    """Keep unknown evidence. Only terminal contact with the specified active area qualifies."""
    emitter, collector = boundary_key(emitter), boundary_key(collector)
    if emitter == collector:
        raise ValueError("Return and collection must use distinct targets")
    active = tuple(active_ids)
    release.rows_for(active, coverage="subset")
    active = set(active)
    missing = tuple(unreleased_ids)
    release.rows_for(missing, coverage="subset")
    missing = set(missing)
    result = {}
    for end in checked_ends(release, ends):
        label = "unknown"
        if end.particle_id in missing:
            if (end.complete or end.reason != "unknown" or end.last is not None
                    or end.stop_s is not None or end.status != "unknown"):
                raise ValueError("Non-release conflicts with recorded motion")
            label = "unreleased"
        elif end.complete:
            if end.reason == "contact" and end.boundary and end.boundary.target:
                target = end.boundary.target
                label = "back_bombardment" if target == emitter else "other_wall"
                if target == collector and end.particle_id in active:
                    label = "collected"
                    active.remove(end.particle_id)
            elif end.reason == "domain_exit":
                label = "escaped"
            elif end.reason == "duration" and end.status == "active":
                label = "flying"
        result[end.particle_id] = label
    if active:
        raise ValueError("Active selection lacks corresponding collector contact")
    return result


def utilization(release, outcomes, collected_energy_j, *,
                usable_energy_window_j=(60 * ELEMENTARY_CHARGE_C, 75 * ELEMENTARY_CHARGE_C)):
    """Use all emitted particles in the denominator, retaining every terminal category."""
    if release.species != electron():
        raise ValueError("Emission must consist of electrons.")
    release.rows_for(outcomes, coverage="complete")
    if any(
        result not in {"back_bombardment", "collected", "other_wall", "escaped", "flying",
                       "unreleased", "unknown"}
        for result in outcomes.values()
    ):
        raise ValueError("Terminal outcomes must cover the emitted population.")
    collected = {p for p, outcome in outcomes.items() if outcome == "collected"}
    rows = release.rows_for(collected_energy_j, coverage="subset")
    energies = array64(list(collected_energy_j.values()))
    if set(collected_energy_j) != collected or energies.shape != rows.shape or np.any(energies < 0):
        raise ValueError("Collected electrons require finite kinetic energies.")
    low, high = vector(usable_energy_window_j, 2)
    if not 0 <= low <= high:
        raise ValueError("Usable energy window must be finite, ordered and nonnegative.")
    release.require_population()
    population = tally(release.weight)
    weights = release.weight[rows]
    usable = (low <= energies) & (energies <= high)
    return {
        "terminal": dict(outcomes),
        "population": population,
        "usable_energy_window_j": (low, high),
        "unresolved_ids": tuple(pid for pid, outcome in outcomes.items() if outcome in ("unknown", "unreleased")),
        "collection_fraction": tally(weights).weight_ratio_to(population),
        "usable_fraction": tally(weights[usable]).weight_ratio_to(population),
    }
