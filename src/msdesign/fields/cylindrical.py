"""Dirichlet solution inside an infinite tube with piecewise constant wall potential."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import i0e, i1e

from ..geometry.placement import xyz
from ..physics.quantities import array64, real64
from .samples import FieldSample, FieldStatus


@dataclass(frozen=True)
class SteppedTube:
    radius_m: float
    edges_m: tuple[float, ...]
    wall_v: tuple[float, ...]
    breaks_s = ()

    def __post_init__(self):
        r = real64(self.radius_m)
        edges, wall = (tuple(map(real64, row)) for row in (self.edges_m, self.wall_v))
        if r <= 0 or len(wall) != len(edges)+1 or np.any(np.diff(edges) <= 0):
            raise ValueError("Require one voltage per interval in a positive-radius tube")
        object.__setattr__(self, "radius_m", r)
        object.__setattr__(self, "edges_m", edges)
        object.__setattr__(self, "wall_v", wall)

    def reference(self, positions_m, *, tolerance=1e-10):
        """Potential and electric field. Integrate in k times radius, without growing exponentials."""
        p, tol = xyz(positions_m), real64(tolerance)
        r = np.linalg.norm(p[..., :2], axis=-1)/self.radius_m
        if not 0 < tol < 1 or np.any(r >= 1):
            raise ValueError("Specify relative quadrature tolerance and interior positions")
        delta = np.diff(self.wall_v)
        z = (p[..., 2, None]-self.edges_m)/self.radius_m

        def kernel(u):
            scale = np.exp(-u*(1-r))/i0e(u)
            phase = np.sin(u*z) @ delta / u if u else z @ delta
            axial = np.cos(u*z) @ delta
            return np.stack((phase*i0e(u*r), -phase*u*i1e(u*r), -axial*i0e(u*r)))*scale

        scale = np.sum(abs(delta))
        if not scale:
            return np.full(r.shape, self.wall_v[0]), np.zeros_like(p)
        result, _, info = quad_vec(kernel, 0., np.inf, epsabs=tol*scale, epsrel=tol,
                                   norm="max", full_output=True)
        if not info.success:
            raise ArithmeticError("Unresolved wall spectrum, check distance to the wall and range")
        v, er, ez = result/np.pi
        direction = np.divide(p[..., :2], (r*self.radius_m)[..., None],
                              where=r[..., None] > 0, out=np.zeros_like(p[..., :2]))
        field = np.concatenate((direction*er[..., None], ez[..., None]), axis=-1)/self.radius_m
        return (self.wall_v[0]+self.wall_v[-1])/2+v, field

    def axis(self, z_m, *, tolerance=1e-10):
        z = array64(z_m)
        p = np.zeros(z.shape+(3,))
        p[..., 2] = z
        v, field = self.reference(p, tolerance=tolerance)
        return v, field[..., 2]

    def sample(self, position_m, time_s):
        real64(time_s)
        p = xyz(position_m)
        if np.hypot(*p[:2]) >= self.radius_m:
            return FieldSample(FieldStatus.OUTSIDE)
        potential, electric = self.reference(p)
        return FieldSample(FieldStatus.VALID, electric, potential_v=float(potential))
