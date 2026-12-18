"""Reproduce a particle's random stream independently of batch order."""

import hashlib
import json

import numpy as np

from ..physics.quantities import integer
from .release import id64, ids


def particle_rng(seed, particle_id, process, *, sample_group):
    """Use a stable group for independent samples that reuse particle IDs."""
    return next(particle_rngs(seed, (particle_id,), process, sample_group=sample_group))


def _key(seed, process, sample_group):
    if not isinstance(process, str) or not process.strip():
        raise ValueError("随机过程须有稳定名称")
    if not isinstance(sample_group, str) or not sample_group.strip():
        raise ValueError("随机样本组须为非空名称")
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
        raise ValueError("共同抽样须按实验、束团或事件区分，产物属于事件")
    if product is not None and (product := id64(product)) < 0:
        raise ValueError("产物序号须非负")
    return _stream([*_key(seed, process, sample_group), scope, id64(index), product])


def uniforms(particle_ids, dimensions, *, seed, sample_group, process):
    """Rows follow IDs. Columns of the same row may drive several correlated quantities."""
    n = integer(dimensions)
    if n < 1:
        raise ValueError("抽样维数须为正")
    particle_ids = ids(particle_ids)
    samples = np.empty((len(particle_ids), n))
    for row, rng in zip(samples, particle_rngs(seed, particle_ids, process, sample_group=sample_group), strict=True):
        rng.random(out=row)
    return samples


def sequence(indices, dimensions, *, method, scramble_seed=None):
    """Select zero-based Halton or Sobol positions, independent of IDs and batch order."""
    from scipy.stats import qmc

    slots, n = ids(indices), integer(dimensions)
    if method not in ("halton", "sobol") or n < 1 or np.any(slots < 0):
        raise ValueError("须指定 halton 或 sobol、正维数和非负原序号")
    seed = None if scramble_seed is None else id64(scramble_seed)
    if seed is not None and seed < 0:
        raise ValueError("序列扰乱种子须非负")
    if method == "sobol" and np.any(slots >= 2**30):
        raise ValueError("超出 30 位 Sobol 序列")
    make = qmc.Halton if method == "halton" else qmc.Sobol
    seq = make(n, scramble=seed is not None, seed=seed)
    out = np.empty((len(slots), n))
    if not len(slots):
        return out
    order = np.argsort(slots)
    ordered = slots[order]
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("抽样序号重复")
    for block in np.split(order, np.flatnonzero(np.diff(ordered) != 1)+1):
        gap = int(slots[block[0]]) - seq.num_generated
        # Halton.fast_forward draws the skipped points in memory.
        while gap:
            chunk = min(gap, 65536) if method == "halton" else gap
            seq.fast_forward(chunk)
            gap -= chunk
        out[block] = seq.random(len(block))
    return out
