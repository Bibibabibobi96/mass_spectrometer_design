"""Independent two-dimensional electrostatic Dirichlet references."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..geometry.solids import Cylinder
from ..physics.quantities import array64, immutable, integer, real64, vector
from .samples import FieldSample, FieldStatus


@dataclass(frozen=True)
class ParallelSteps:
    """Identical stepped potentials on infinite walls x=+/-a. Invariant along y."""
    half_gap_m: float
    edges_z_m: tuple[float, ...]
    potentials_v: tuple[float, ...]
    breaks_s = ()

    def __post_init__(self):
        gap = real64(self.half_gap_m)
        edges = tuple(map(real64, self.edges_z_m))
        if gap <= 0 or not edges or np.any(np.diff(edges) <= 0):
            raise ValueError("Specify a positive half gap and ordered step positions")
        object.__setattr__(self, "half_gap_m", gap)
        object.__setattr__(self, "edges_z_m", edges)
        object.__setattr__(self, "potentials_v", vector(self.potentials_v, len(edges)+1))

    def evaluate(self, x_m, z_m):
        """Return potential, Ex and Ez at broadcast coordinates strictly inside the channel."""
        x, z = np.broadcast_arrays(array64(x_m), array64(z_m))
        if np.any(abs(x) >= self.half_gap_m):
            raise ValueError("Probe outside the open channel")
        k = np.pi/(2*self.half_gap_m)
        u, v = k*(z[..., None]-self.edges_z_m), k*x[..., None]
        # Evaluate sinh/cosh and sech separately to avoid overflow in the far field.
        t = np.exp(-abs(u))
        sech, tanh = 2*t/(1+t*t), np.tanh(u)
        c, s = np.cos(v), np.sin(v)
        jumps = np.diff(self.potentials_v)
        potential = self.potentials_v[0] + (.5 + np.arctan2(tanh, c*sech)/np.pi) @ jumps
        scale = -k/np.pi*sech/(tanh**2+(c*sech)**2)
        return potential, (scale*tanh*s) @ jumps, (scale*c) @ jumps

    def sample(self, position_m, time_s):
        x, _, z = vector(position_m, 3)
        real64(time_s)
        if abs(x) >= self.half_gap_m:
            return FieldSample(FieldStatus.OUTSIDE)
        potential, ex, ez = self.evaluate(x, z)
        return FieldSample(FieldStatus.VALID, (ex, 0., ez), potential_v=potential)


@dataclass(frozen=True)
class CircularSection:
    """Centers in section coordinates. All listed conductors extend indefinitely."""

    circles_m: tuple[tuple[float, float, float], ...]
    potentials_v: tuple[float, ...]
    shield_m: float
    shield_v: float

    def __post_init__(self):
        radius = real64(self.shield_m)
        circles = tuple(tuple(map(real64, c)) for c in self.circles_m)
        voltages = tuple(map(real64, self.potentials_v))
        if not circles or len(circles) != len(voltages):
            raise ValueError("Supply one voltage per circle")
        if any(a <= 0 or np.hypot(x, y)+a >= radius for x, y, a in circles):
            raise ValueError("Circles must be strictly inside the shield")
        for (x, y, a), (u, v, b) in combinations(circles, 2):
            if np.hypot(x-u, y-v) <= a+b:
                raise ValueError("Touching or overlapping conductors")
        object.__setattr__(self, "circles_m", circles)
        object.__setattr__(self, "potentials_v", voltages)
        object.__setattr__(self, "shield_m", radius)
        object.__setattr__(self, "shield_v", real64(self.shield_v))

    @classmethod
    def from_slice(cls, electrodes, voltages_v, *, z_m, shield_m, shield_v):
        """Freeze only the conductors intersected by this local section."""
        circles, potentials = [], []
        z = real64(z_m)
        for e in electrodes:
            shape, pose = e.body.shape, e.body.placement
            if type(shape) is not Cylinder or not np.array_equal(pose.rotation[:,2], (0, 0, 1)):
                raise ValueError("Only parallel circular cylinders are supported")
            x, y, start = pose.translation_m
            if z in (start, start+shape.length_m):
                raise ValueError("Ambiguous slice on an end face")
            if start < z < start+shape.length_m:
                circles.append((x, y, shape.radius_m))
                potentials.append(voltages_v[e.group])
        return cls(circles, potentials, shield_m, shield_v)

    def sample(self, xy_m, *, nodes, source_fraction, residual_limit_v):
        """Image-charge collocation. Return potential, E_xy and held-out boundary error."""
        count, f, limit = integer(nodes), real64(source_fraction), real64(residual_limit_v)
        if count < 4 or not 0 < f < 1 or limit <= 0:
            raise ValueError("Specify source placement, resolution and positive voltage tolerance")
        xy = array64(xy_m)
        if xy.shape[-1:] != (2,) or not xy.size:
            raise ValueError("Expected section coordinates")
        z = (xy[...,0]+1j*xy[...,1])/self.shield_m
        x, y, a = np.array(self.circles_m).T/self.shield_m
        centers = x+1j*y
        if np.any(abs(z) >= 1) or np.any(abs(z[...,None]-centers) <= a):
            raise ValueError("Probe outside vacuum")
        angles = np.arange(count)*2*np.pi/count
        def ring(scale, shift):
            return (centers[:,None]+(scale*a[:,None])*np.exp(1j*(angles+shift))).ravel()
        sources = ring(f, 0.)
        # Disk Green function. Images enforce constant potential on the entire shield.
        def kernel(points):
            w = points[..., None]
            return np.log(abs((1-w*sources.conj())/(w-sources)))
        rhs = np.repeat(np.subtract(self.potentials_v, self.shield_v), count)
        weights, _, rank, _ = np.linalg.lstsq(kernel(ring(1., 0.)), rhs, rcond=None)
        error = np.max(abs(kernel(ring(1., np.pi/count)) @ weights-rhs))
        if rank != len(weights) or not np.isfinite(error) or error > limit:
            raise ValueError(f"Unresolved boundary, rank {rank}/{len(weights)}, residual {error} V")
        potential = self.shield_v + kernel(z) @ weights
        w = z[..., None]
        negative_derivative = (1/(w-sources)+sources.conj()/(1-w*sources.conj())) @ weights
        electric = np.stack((negative_derivative.real, -negative_derivative.imag), axis=-1)/self.shield_m
        return immutable(np.asarray(potential)), immutable(electric), float(error)
