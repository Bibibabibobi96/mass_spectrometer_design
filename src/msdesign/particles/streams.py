"""Reproduce a particle's random stream independently of batch order."""

from ..physics.quantities import int64
from ..physics.streams import generator, stream_key


def particle_rng(seed, particle_id, process, *, sample_group):
    """Use a stable group for independent samples that reuse particle IDs."""
    return next(particle_rngs(seed, (particle_id,), process, sample_group=sample_group))


def particle_rngs(seed, particle_ids, process, *, sample_group):
    """Validate shared conditions once, even for an empty batch. Yield one stream at a time."""
    seed, process, sample_group = stream_key(seed, process, sample_group)
    for pid in particle_ids:
        yield generator([seed, int64(pid), process, sample_group])
