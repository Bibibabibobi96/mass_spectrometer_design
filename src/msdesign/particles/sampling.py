"""Reproduce a particle's random stream independently of batch order."""

import hashlib
import json

import numpy as np

from .release import ids


def particle_rng(seed, particle_id, process, *, sample_group=None):
    """Use a stable group for independent samples that reuse particle IDs."""
    if not isinstance(process, str) or not process.strip():
        raise ValueError("随机过程须有稳定名称")
    key = [int(ids([seed])[0]), int(ids([particle_id])[0]), process]
    # Keep the original three-part key byte-for-byte for historical IP replays.
    if sample_group is not None:
        if not isinstance(sample_group, str) or not sample_group.strip():
            raise ValueError("随机样本组须为非空名称")
        key.append(sample_group)
    encoded = json.dumps(key, ensure_ascii=False).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(encoded).digest(), "big")
    return np.random.Generator(np.random.PCG64(entropy))
