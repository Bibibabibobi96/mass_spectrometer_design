"""Shared rectilinear stencils in local coordinates. No extrapolation."""

from itertools import product
from math import prod

import numpy as np


def _stencil(axis, x):
    hi = np.searchsorted(axis, x)
    if x == axis[hi]:
        return ((hi, 1.),)
    f = (x-axis[hi-1]) / (axis[hi]-axis[hi-1])
    return ((hi-1, 1-f), (hi, f))


def nodes_at(axes, point, scale):
    choices = []
    for axis, x in zip(axes, point, strict=True):
        if not axis[0] <= x <= axis[-1]:
            # Inverse placement can round a projected face just past its end node.
            bound = axis[0] if x < axis[0] else axis[-1]
            if abs(x-bound) > 8*np.finfo(float).eps*scale:
                return ()
            x = bound
        choices.append(_stencil(axis, x))
    return tuple((tuple(i for i, _ in cell), prod(w for _, w in cell))
                 for cell in product(*choices))


def missing_cuts(missing):
    """Indices of interior faces at which stencil validity can change."""
    for i in range(missing.ndim):
        change = np.diff(np.moveaxis(missing, i, 0), axis=0).reshape(missing.shape[i]-1, -1).any(axis=1)
        for j in np.flatnonzero(change[:-1] | change[1:]):
            yield i, j+1
