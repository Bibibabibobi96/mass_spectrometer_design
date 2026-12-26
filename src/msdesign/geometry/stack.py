"""Anchored axial dimensions. One optional free gap absorbs a fixed length constraint."""
from dataclasses import dataclass
from math import fsum, hypot
from typing import Literal, get_args

from ..physics.quantities import real64
from .solids import Box, Cylinder, half_widths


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


def ring_names(keys, defaults, reserved):
    """Generated names become persistent design inputs before a ring acquires local edits or wiring."""
    defaults = tuple(defaults)
    names = tuple(keys) or defaults
    if (len(names) != len(defaults) or len(set(names)) != len(names) or
            any(not isinstance(k, str) or not k.strip() or "/" in k or k in reserved for k in names)):
        raise ValueError("Specify one unique ring key per center after changing the stack")
    return names


def ordered_values(rows, keys, convert):
    """Normalize sparse named dimensions, rejecting duplicates and unrecognized names."""
    values = {}
    for name, raw in rows:
        if name not in keys or name in values:
            raise ValueError("Specify each known member at most once")
        values[name] = convert(raw)
    return tuple((name, values[name]) for name in keys if name in values)


def size_axes(size, axes=("x", "y")):
    return ("diameter",) if size and len(size) == 1 else axes


def plate(size_m, thickness):
    if len(size_m) == 1:
        return Cylinder(real64(size_m[0])/2, thickness)
    if len(size_m) == 2:
        return Box(*size_m, thickness)
    raise ValueError("Specify one diameter or two full side lengths")


def plane_size(size_m):
    if size_m is None:
        return {}
    if len(size_m) == 1:
        return {"radius_m": real64(size_m[0])/2}
    return {"half_widths_m": tuple(real64(x)/2 for x in size_m)}


def rim_m(outer, inner):
    """Minimum centered clearance between two circular or rectangular cross sections."""
    x, y = half_widths(inner)
    if isinstance(outer, Cylinder) and isinstance(inner, Box):
        return outer.radius_m - hypot(x, y)
    a, b = half_widths(outer)
    return min(a-x, b-y)


def stack_feature_m(start, stop, rings):
    """Smallest ring thickness, material rim or free axial gap in an ordered stage."""
    minimum = stop-start
    previous = start
    for body in rings:
        z = body.placement.translation_m[2]
        stock = body.shape.base
        if z > previous:
            minimum = min(minimum, z-previous)
        minimum = min(minimum, stock.length_m, rim_m(stock, body.shape.tools[0]))
        previous = z + stock.length_m
    return min(minimum, stop-previous)


GRID_SIZES = {"advanced": True, "axis_names": lambda rows: (
    (name, ("name", ("aperture", size_axes(size)))) for name, size in rows),
    "hint": "Ideal grids only. Each row specifies the grid key and [diameter] or [X, Y]."}


def ring_sizes(rows, names, *, opening):
    """Sparse overrides follow the physical ring order, independent of input row order."""
    def convert(pair):
        thickness, aperture = pair
        if thickness is None and aperture is None:
            raise ValueError("Specify thickness or aperture once per named ring")
        if thickness is not None:
            thickness = real64(thickness)
            if thickness <= 0:
                raise ValueError("Ring thickness must be positive")
        return thickness, None if aperture is None else opening(aperture)
    pairs = ((name, (t, a)) for name, t, a in rows)
    return tuple((name, *pair) for name, pair in ordered_values(pairs, names, convert))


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
