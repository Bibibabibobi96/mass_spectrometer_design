"""Anchored axial dimensions. One optional free gap absorbs a fixed length constraint."""
from dataclasses import dataclass
from math import fsum
from typing import Literal, get_args

from ..physics.quantities import real64


@dataclass(frozen=True)
class AffineLength:
    """One local length input, with optional dimensionless gain and offset."""
    gain: float = 1.
    offset_m: float = 0.

    def __post_init__(self):
        if not real64(self.gain):
            raise ValueError("A constant dimension needs no linked input")
        real64(self.offset_m)

    def at(self, length_m):
        return real64(self.gain * real64(length_m) + self.offset_m)


StackFace = Literal["front", "center", "back"]


def ring_sizes(rows, names, *, opening):
    """Sparse overrides follow the physical ring order, independent of input row order."""
    sizes = {}
    for name, thickness, aperture in rows:
        if not isinstance(name, str) or name in sizes or (thickness is None and aperture is None):
            raise ValueError("Specify thickness or aperture once per named ring")
        if thickness is not None:
            thickness = real64(thickness)
            if thickness <= 0:
                raise ValueError("Ring thickness must be positive")
        sizes[name] = thickness, None if aperture is None else opening(aperture)
    ordered = tuple((name, *sizes[name]) for name in names if name in sizes)
    if len(ordered) != len(sizes):
        raise ValueError("Unknown ring in size overrides")
    return ordered


def stack_positions(thicknesses_m, gaps_m, *, anchor=0, face="front", length_m=None):
    """Return starts and actual gaps relative to the named plate's chosen face."""
    sizes = tuple(map(real64, thicknesses_m))
    gaps = [None if g is None else real64(g) for g in gaps_m]
    if (len(sizes) != len(gaps)+1 or min(sizes) <= 0 or not 0 <= anchor < len(sizes)
            or face not in get_args(StackFace)):
        raise ValueError("Invalid stack sizes, reference plate or face")
    if gaps.count(None) != int(length_m is not None):
        raise ValueError("Fixed stack length requires exactly one compensating gap")
    if length_m is not None:
        gaps[gaps.index(None)] = real64(length_m) - fsum((*sizes, *(g for g in gaps if g is not None)))
    if any(g < 0 for g in gaps):
        raise ValueError("Stack has a negative gap")
    starts = [0.]
    for thickness, gap in zip(sizes[:-1], gaps, strict=True):
        starts.append(starts[-1] + thickness + gap)
    origin = starts[anchor] + {"front": 0., "center": .5, "back": 1.}[face]*sizes[anchor]
    return tuple(z-origin for z in starts), tuple(gaps)
