"""Deterministic random inputs keyed by physical process and sample group."""

import hashlib
import json

import numpy as np

from .quantities import int64


def stream_key(seed, process, sample_group):
    if not isinstance(process, str) or not process.strip():
        raise ValueError("Random process needs stable name")
    if not isinstance(sample_group, str) or not sample_group.strip():
        raise ValueError("Empty random sample group name")
    return int64(seed), process, sample_group


def generator(key):
    encoded = json.dumps(key, ensure_ascii=False).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(encoded).digest(), "big")
    return np.random.Generator(np.random.PCG64(entropy))


def shared_rng(seed, process, *, sample_group, scope, index, product=None):
    """Draw once per experiment, pulse or event. A product slot is local to one event."""
    if scope not in ("experiment", "pulse", "event") or (product is not None and scope != "event"):
        raise ValueError("Specify experiment, bunch or event sampling, products belong to events")
    if product is not None and (product := int64(product)) < 0:
        raise ValueError("Negative product index")
    return generator([*stream_key(seed, process, sample_group), scope, int64(index), product])
