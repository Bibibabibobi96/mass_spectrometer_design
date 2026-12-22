"""Additional, non-flying native PA# evidence for same-voltage contact ambiguities."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from ...geometry.electrodes import members
from ...tracing.terminal import Attribution
from ..desktop import file_stamp
from .geometry import native_gem
from .terminal import _ContactGrid
from .trajectories import _evidence


def body_gems(geometry, **options):
    """Submit each projection separately with geometry_request. Do not solve or fly them."""
    rows = tuple((name, replace(e, group=e.body.name)) for name, e in members(geometry))
    return tuple(native_gem(replace(geometry, members=order), **options) for order in (rows, rows[::-1]))


def _unanimous(labels, forward, reverse, groups):
    for targets in (forward, reverse):
        if {node: groups[key] for node, key in targets.items()} != labels:
            raise ValueError("Body occupancy does not reproduce the original PA# labels")
    keys = set(forward.values()) | set(reverse.values())
    return next(iter(keys)) if len(keys) == 1 else None


def contact_targets(flight, geometry, arrays, **options):
    """Supplement ambiguous targets only. Matching native nodes cannot certify surface accuracy."""
    evidence = _evidence(flight.work, flight.source)
    if (evidence is None or len(evidence.grids) != 1 or "windows" in evidence.config
            or options.get("ideal_grids") != ()):
        raise ValueError("Require one native solid array with no ideal grids")
    original, = evidence.grids
    original_gem = native_gem(geometry, **options)
    path = Path(original.config["labels"])
    if (path.with_name("geometry.gem").read_text(encoding="ascii") != original_gem.gem
            or not np.array_equal(options.get("origin_m", (0.,)*3), original.origin)
            or not np.array_equal(original.step, original.pitch)):
        raise ValueError("Original GEM or installation differs")
    lookup = {(name, e.body.name): original_gem.groups[name, e.group] for name, e in geometry.members}
    witnesses = []
    for work, witness in zip(arrays, body_gems(geometry, **options), strict=True):
        folder = Path(work)
        if (folder/"geometry.gem").read_text(encoding="ascii") != witness.gem:
            raise ValueError("Body labels require both native projections in order")
        pa = folder/"geometry.pa#"
        grid = _ContactGrid(dict(labels=pa, stamp=file_stamp(pa), origin_m=original.origin, owners=[],
                                 mirror_x=original.mirror_x),
                            dict(shape=original.shape, pitch_mm=original.pitch*1e3,
                                 mirror=[original.mirror_x, False, False]))
        witnesses.append((grid, {number: key for key, number in witness.groups.items()}))
    result = {}
    for track in flight.tracks:
        boundary = track.end.boundary
        if boundary and boundary.basis is Attribution.AMBIGUOUS:
            point = track.position_m[-1]
            maps = [{node: names[label] for node, label in grid.touching(point).items()}
                    for grid, names in witnesses]
            result[track.particle_id] = _unanimous(original.touching(point), *maps, lookup)
    return result
