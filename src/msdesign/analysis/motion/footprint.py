"""Spatial support of recorded motion, without solver or geometry dependencies."""

from collections import defaultdict
from itertools import product
from typing import NamedTuple

import numpy as np

from ...physics.quantities import integer, real64, vector
from ...tracing.motion import checked_tracks
from ...tracing.terminal import StopReason
from ..statistics import Tally, tally


class Footprint(NamedTuple):
    population: Tally
    cells: int
    bounds_m: tuple


def swept_cells(source, tracks, *, origin_m, cell_m, margin_m, acceleration_bound_m_s2, max_cells):
    """Cover every smooth chord with its interpolation bound, then coalesce adjacent x cells."""
    source.require_population()
    origin = np.asarray(vector(origin_m, 3))
    h, pad, bound = map(real64, (cell_m, margin_m, acceleration_bound_m_s2))
    limit = integer(max_cells)
    if h <= 0 or min(pad, bound) < 0 or limit <= 0:
        raise ValueError("Specify positive cells and capacity, nonnegative margin and acceleration bound")
    lines = defaultdict(set)
    count = 0

    def cover(p, q, radius):
        nonlocal count
        lo = np.floor((np.minimum(p, q)-origin-radius)/h)
        hi = np.floor((np.maximum(p, q)-origin+radius)/h)
        if np.prod(hi-lo+1) > limit:
            raise ValueError("Trajectory coverage exceeds cell budget")
        axes = [range(int(a), int(b)+1) for a, b in zip(lo, hi)]
        for x, y, z in product(*axes):
            row = lines[y, z]
            if x not in row:
                count += 1
                if count > limit:
                    raise ValueError("Trajectory coverage exceeds cell budget")
                row.add(x)

    for track, birth, point in zip(checked_tracks(source, tracks), source.time_s, source.position_m):
        end = track.end
        if (not end.complete or end.reason in (StopReason.UNKNOWN, StopReason.SOLVER_FAILURE)
                or track.time_s[0] != birth or track.time_s[-1] != end.stop_s
                or not np.array_equal(track.position_m[0], point)):
            raise ValueError("Trajectory coverage must include birth to end for all particles including early stops, losses and missing data")
        cover(point, point, pad)
        for a, b, dt in zip(track.position_m, track.position_m[1:], np.diff(track.time_s)):
            if not dt:  # Same point, separate pre/post collision velocities.
                continue
            radius = pad+bound*dt**2/8
            steps = max(1, int(np.ceil(np.max(np.abs(b-a))/h)))
            if steps > limit:
                raise ValueError("Trajectory coverage exceeds cell budget")
            previous = a
            for i in range(1, steps+1):
                current = b if i == steps else a+(b-a)*(i/steps)
                cover(previous, current, radius)
                previous = current
    boxes = []
    for (y, z), xs in sorted(lines.items()):
        left = right = min(xs)
        for x in sorted(xs)+[max(xs)+2]:
            if x > right+1:
                boxes.append((tuple(origin+h*np.array([left, y, z])),
                              tuple(origin+h*np.array([right+1, y+1, z+1]))))
                left = x
            right = x
    return Footprint(tally(source.weight), count, tuple(boxes))
