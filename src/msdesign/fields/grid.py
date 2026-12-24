"""Shared rectilinear stencils in local coordinates. No extrapolation."""

from itertools import product
from math import prod

import numpy as np


def _stencil(axis, x, error):
    # A represented node has only its own weight, even next to missing data.
    hi = int(np.searchsorted(axis, x))
    for i in (hi, hi-1):
        if 0 <= i < len(axis) and abs(x-axis[i]) <= error:
            if ((i and abs(x-axis[i-1]) <= error)
                    or (i+1 < len(axis) and abs(x-axis[i+1]) <= error)):
                raise ValueError("Coordinate precision cannot distinguish grid nodes")
            return ((i, 1.),)
    if hi == 0 or hi == len(axis):
        return ()
    f = (x-axis[hi-1]) / (axis[hi]-axis[hi-1])
    return ((hi-1, 1-f), (hi, f))


def nodes_at(axes, point, error):
    choices = [_stencil(*args) for args in zip(axes, point, error, strict=True)]
    return tuple((tuple(i for i, _ in cell), prod(w for _, w in cell))
                 for cell in product(*choices))


def batch_nodes(axes, points, errors):
    """Pair each coordinate with a bracket, collapsing a represented node to itself."""
    inside = np.ones(len(points), dtype=bool)
    choices = []
    for axis, x, error in zip(axes, points.T, errors.T, strict=True):
        j = np.searchsorted(axis, x)
        hi = np.minimum(j, len(axis)-1)
        lo = np.maximum(j-1, 0)
        node = np.where(abs(axis[hi]-x) <= error, hi, lo)
        exact = abs(axis[node]-x) <= error
        for step in (-1, 1):
            k = (node+step).clip(0, len(axis)-1)
            if np.any(exact & (k != node) & (abs(axis[k]-x) <= error)):
                raise ValueError("Coordinate precision cannot distinguish grid nodes")
        inside &= exact | (hi != lo)
        lo, hi = np.where(exact, node, lo), np.where(exact, node, hi)
        f = np.divide(x-axis[lo], axis[hi]-axis[lo], out=np.zeros_like(x), where=lo != hi)
        choices.append(((lo, 1-f), (hi, f)))
    shape = tuple(map(len, axes))
    nodes = tuple((np.ravel_multi_index(tuple(i for i, _ in cell), shape), prod(w for _, w in cell))
                  for cell in product(*choices))
    return inside, nodes


def interpolate(data, nodes, rows):
    """Keep xyz product order. Inactive channels never read a missing neighbour."""
    flat = data.reshape(-1, 3)
    return sum(w[rows, None] * np.take(flat, i[rows], axis=0) for i, w in nodes)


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
        raise ValueError("Uniform 3D grid requires six faces and interior nodes")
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
        raise ValueError("Missing boundary potential for solve")
    return idstn(dstn(rhs, type=1, norm="ortho") / eigenvalues, type=1, norm="ortho")
