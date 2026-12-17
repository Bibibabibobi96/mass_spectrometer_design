"""Reproduce a particle's random stream independently of batch order."""

import hashlib
import json

import numpy as np

from .release import id64


def particle_rng(seed, particle_id, process, *, sample_group):
    """Use a stable group for independent samples that reuse particle IDs."""
    return next(particle_rngs(seed, (particle_id,), process, sample_group=sample_group))


def particle_rngs(seed, particle_ids, process, *, sample_group):
    """Validate shared conditions once, even for an empty batch. Yield one stream at a time."""
    seed = id64(seed)
    if not isinstance(process, str) or not process.strip():
        raise ValueError("随机过程须有稳定名称")
    if not isinstance(sample_group, str) or not sample_group.strip():
        raise ValueError("随机样本组须为非空名称")
    for pid in particle_ids:
        key = [seed, id64(pid), process, sample_group]
        encoded = json.dumps(key, ensure_ascii=False).encode("utf-8")
        entropy = int.from_bytes(hashlib.sha256(encoded).digest(), "big")
        yield np.random.Generator(np.random.PCG64(entropy))
