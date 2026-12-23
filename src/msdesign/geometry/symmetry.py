"""Spatial correspondence for scalar boundary problems, including reflections."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..physics.quantities import array64, immutable, vector
from .electrodes import members
from .extent import Extent
from .placement import xyz
from .solids import Box, Cylinder


@dataclass(frozen=True, eq=False)
class Isometry:
    matrix: np.ndarray
    translation_m: tuple[float, float, float] = (0., 0., 0.)

    def __post_init__(self):
        r = array64(self.matrix)
        if r.shape != (3, 3) or not np.allclose(r @ r.T, np.eye(3), atol=1e-14, rtol=0.):
            raise ValueError("An isometry requires an orthogonal matrix")
        object.__setattr__(self, "matrix", immutable(r))
        object.__setattr__(self, "translation_m", vector(self.translation_m, 3))

    def position(self, positions_m):
        return xyz(positions_m) @ self.matrix.T + self.translation_m

    def matches(self, point_m, other_m):
        """Compare represented differences instead of subtracting a rounded centre twice."""
        return bool(np.all(xyz(other_m)-xyz(point_m) @ self.matrix.T == self.translation_m))


def _signature(body, transform):
    shape, pose = body.shape, body.placement
    if type(shape) not in (Box, Cylinder):
        return None
    rotation = transform @ pose.rotation
    if not np.isin(rotation, (-1, 0, 1)).all():
        return None
    center = pose.position((0., 0., shape.length_m/2))
    if type(shape) is Cylinder:
        return center, (shape, tuple(abs(rotation[:, 2])))
    spans = abs(rotation) @ (shape.width_m, shape.depth_m, shape.length_m)
    return center, (Box, tuple(spans))


def box_correspondence(geometry, domain: Extent, transform: Isometry):
    """Match complete solids in an axis-aligned box. Empty means broken, None unproved."""
    r = transform.matrix
    if not np.isin(r, (-1, 0, 1)).all():
        return None
    span = np.subtract(domain.high_m, domain.low_m)
    center = np.add(domain.low_m, domain.high_m)/2
    if not np.array_equal(abs(r) @ span, span) or not transform.matches(center, center):
        return ()
    original, mapped = defaultdict(dict), defaultdict(dict)
    for name, electrode in members(geometry):
        if len(electrode.terminals) != 1:
            return None  # Matching the solid alone cannot prove the axial profile.
        body = electrode.body
        source = _signature(body, np.eye(3))
        target = _signature(body, r)
        if source is None or target is None:
            return None
        lo, hi = body.bounds_m
        if np.any(lo < domain.low_m) or np.any(hi > domain.high_m):
            return None
        group = (name, electrode.group)
        key = tuple(source[0])
        if key in original[source[1]]:
            return None
        original[source[1]][key] = group
        mapped[target[1]][tuple(r @ target[0])] = group
    pairs = []
    # Translation preserves lexicographic order. Match every body once within each shape.
    for shape, sources in mapped.items():
        targets = original[shape]
        if len(sources) != len(targets):
            return ()
        for a, b in zip(sorted(sources), sorted(targets), strict=True):
            if not np.array_equal(np.subtract(b, a), transform.translation_m):
                return ()
            pairs.append((sources[a], targets[b]))
    return tuple(pairs)
