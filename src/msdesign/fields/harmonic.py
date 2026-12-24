"""Manufactured vacuum solutions. Coordinates are in the experiment frame."""

from dataclasses import dataclass

import numpy as np

from ..geometry.placement import xyz
from ..physics.quantities import real64
from .samples import FieldSample, FieldStatus


def _sample(field, position_m, time_s):
    real64(time_s)
    potential, electric = field.reference(position_m)
    return FieldSample(FieldStatus.VALID, electric, potential_v=potential)


@dataclass(frozen=True)
class AxialQuadrupole:
    """A linearly varying quadrupole and axial potential with no end fringe."""

    radius_m: float
    length_m: float
    base_v: float
    change_v: float
    axial_v: float
    breaks_s = ()
    sample = _sample

    def __post_init__(self):
        for name in ("radius_m", "length_m", "base_v", "change_v", "axial_v"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if min(self.radius_m, self.length_m) <= 0:
            raise ValueError("Specify positive length scales")

    def reference(self, positions_m):
        x, y, z = np.moveaxis(xyz(positions_m), -1, 0)
        q = (x*x-y*y)/self.radius_m**2
        a = self.base_v+self.change_v*(z/self.length_m)
        gradient = 2*a/self.radius_m**2
        ez = -(self.axial_v+self.change_v*q)/self.length_m
        return a*q+self.axial_v*(z/self.length_m), np.stack((-gradient*x, gradient*y, ez), axis=-1)


@dataclass(frozen=True)
class HarmonicMode:
    """Separable cos-cos-sinh mode normalized at z=length_m."""

    wavenumber_rad_m: float
    length_m: float
    amplitude_v: float
    breaks_s = ()
    sample = _sample

    def __post_init__(self):
        for name in ("wavenumber_rad_m", "length_m", "amplitude_v"):
            object.__setattr__(self, name, real64(getattr(self, name)))
        if min(self.wavenumber_rad_m, self.length_m) <= 0:
            raise ValueError("Specify positive spatial frequency and length")

    def reference(self, positions_m):
        k = self.wavenumber_rad_m
        x, y, z = np.moveaxis(k*xyz(positions_m), -1, 0)
        h = np.sqrt(2.)*z
        top = np.sqrt(2.)*k*self.length_m
        # Scale the ratio before exponentiation, even for very short wavelengths.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            factor = self.amplitude_v*np.exp(abs(h)-top)/(-np.expm1(-2*top))
            amplitude = np.sign(h)*factor*(-np.expm1(-2*abs(h)))
            dz = np.sqrt(2.)*k*factor*(1+np.exp(-2*abs(h)))
            cx, cy = np.cos(x), np.cos(y)
            electric = (k*np.sin(x)*cy*amplitude, k*cx*np.sin(y)*amplitude, -cx*cy*dz)
            return amplitude*cx*cy, np.stack(electric, axis=-1)
