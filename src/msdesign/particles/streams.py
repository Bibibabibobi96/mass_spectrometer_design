"""Reproduce a particle's random stream independently of batch order."""

import hashlib
import json

import numpy as np

from .release import id64, ids


def particle_rng(seed, particle_id, process, *, sample_group):
    """Use a stable group for independent samples that reuse particle IDs."""
    return next(particle_rngs(seed, (particle_id,), process, sample_group=sample_group))


def _key(seed, process, sample_group):
    if not isinstance(process, str) or not process.strip():
        raise ValueError("Random process needs stable name")
    if not isinstance(sample_group, str) or not sample_group.strip():
        raise ValueError("Empty random sample group name")
    return id64(seed), process, sample_group


def _stream(key):
    encoded = json.dumps(key, ensure_ascii=False).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(encoded).digest(), "big")
    return np.random.Generator(np.random.PCG64(entropy))


def particle_rngs(seed, particle_ids, process, *, sample_group):
    """Validate shared conditions once, even for an empty batch. Yield one stream at a time."""
    seed, process, sample_group = _key(seed, process, sample_group)
    for pid in particle_ids:
        yield _stream([seed, id64(pid), process, sample_group])


def shared_rng(seed, process, *, sample_group, scope, index, product=None):
    """Draw once per experiment, pulse or event. A product slot is local to one event."""
    if scope not in ("experiment", "pulse", "event") or (product is not None and scope != "event"):
        raise ValueError("Specify experiment, bunch or event sampling, products belong to events")
    if product is not None and (product := id64(product)) < 0:
        raise ValueError("Negative product index")
    return _stream([*_key(seed, process, sample_group), scope, id64(index), product])
