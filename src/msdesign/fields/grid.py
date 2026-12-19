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


def harmonic_interior(boundary_v):
    """Solve Laplace on a uniform cubic-spacing box. Only the six boundary faces are data."""
    from scipy.fft import dstn, idstn

    box = np.asarray(boundary_v)
    if box.ndim != 3 or min(box.shape) < 3 or box.dtype.kind not in "iuf":
        raise ValueError("等间距三维网格须有六个表面和内部节点")
    # Common spacing cancels on both sides of the discrete Dirichlet equation.
    rhs = np.zeros(tuple(n-2 for n in box.shape))
    eigenvalues = np.zeros_like(rhs)
    for axis, n in enumerate(rhs.shape):
        b, face = (np.moveaxis(x, axis, 0) for x in (rhs, box))
        b[0] += face[0, 1:-1, 1:-1]
        b[-1] += face[-1, 1:-1, 1:-1]
        wave = np.pi*np.arange(1, n+1)/(2*(n+1))
        np.moveaxis(eigenvalues, axis, 0)[:] += (4*np.sin(wave)**2)[:, None, None]
    if not np.isfinite(rhs).all():
        raise ValueError("求解所需的边界电势缺测")
    return idstn(dstn(rhs, type=1, norm="ortho") / eigenvalues, type=1, norm="ortho")
