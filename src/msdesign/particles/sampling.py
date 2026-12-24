"""Random and low-discrepancy coordinates for particle distributions."""

import numpy as np

from ..physics.quantities import int64, integer, integers64
from .streams import particle_rngs


def uniforms(particle_ids, dimensions, *, seed, sample_group, process):
    """Rows follow IDs. Columns of the same row may drive several correlated quantities."""
    n = integer(dimensions)
    if n < 1:
        raise ValueError("Positive sampling dimension required")
    particle_ids = integers64(particle_ids)
    samples = np.empty((len(particle_ids), n))
    for row, rng in zip(samples, particle_rngs(seed, particle_ids, process, sample_group=sample_group), strict=True):
        rng.random(out=row)
    return samples


def sequence(indices, dimensions, *, method, scramble_seed=None):
    """Select zero-based Halton or Sobol positions, independent of IDs and batch order."""
    from scipy.stats import qmc

    slots, n = integers64(indices), integer(dimensions)
    if method not in ("halton", "sobol") or n < 1 or np.any(slots < 0):
        raise ValueError("Specify halton or sobol, positive dimension and nonnegative index")
    seed = None if scramble_seed is None else int64(scramble_seed)
    if seed is not None and seed < 0:
        raise ValueError("Negative scrambling seed")
    if method == "sobol" and np.any(slots >= 2**30):
        raise ValueError("Exceeded 30-bit Sobol sequence")
    make = qmc.Halton if method == "halton" else qmc.Sobol
    seq = make(n, scramble=seed is not None, seed=seed)
    out = np.empty((len(slots), n))
    if not len(slots):
        return out
    order = np.argsort(slots)
    ordered = slots[order]
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("Duplicate sample index")
    for block in np.split(order, np.flatnonzero(np.diff(ordered) != 1)+1):
        gap = int(slots[block[0]]) - seq.num_generated
        # Halton.fast_forward draws the skipped points in memory.
        while gap:
            chunk = min(gap, 65536) if method == "halton" else gap
            seq.fast_forward(chunk)
            gap -= chunk
        out[block] = seq.random(len(block))
    return out
