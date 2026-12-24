"""Random inputs and actual offspring of accepted events, independent of solver steps."""

from collections import defaultdict

from .provenance import Production
from .release import ParticleRelease
from ..physics.quantities import int64

EVENT_STREAM = "PCG64/gas-v1"


def event_rng(seed, cohort, pid, number, purpose, *, sample_group):
    """Separate free paths, channel, target and scattering draws for each real event."""
    from .streams import particle_rng

    scope = "-" if cohort is None else f"{len(cohort)}:{cohort}"
    return particle_rng(seed, pid, f"{EVENT_STREAM}/{scope}/{int64(number)}/{purpose}", sample_group=sample_group)


def offspring(source, events):
    """One named cohort per process, occurrence and product slot, preserving int64 parent IDs."""
    groups = defaultdict(list)
    links = []
    for pid, number, model, time, point, emitted in events:
        if not links:
            source.require_population()
            if not source.cohort:
                raise ValueError("Physical production requires named population")
        scope = f"{source.cohort}/{number}/{len(model)}:{model}"
        products = []
        for slot, (species, velocity) in enumerate(emitted):
            name = f"{scope}/{slot}"
            groups[name, species].append((pid, time, point, velocity))
            products.append((name, pid))
        links.append(Production((scope, pid), model, time, point,
                                ((source.cohort, pid),), tuple(products)))
    births = []
    for (name, species), rows in groups.items():
        ids, times, points, speeds = zip(*rows, strict=True)
        weights = source.weight[source.rows_for(ids, coverage="subset")]
        births.append(ParticleRelease(species, ids, weights, times, points, speeds, cohort=name,
                                      weight_kind=source.weight_kind, weight_basis=source.weight_basis,
                                      state_kind="secondary"))
    return tuple(births), tuple(links)
