"""Continuous experiment in the cell frame. Children are installed once."""
from math import pi

from ....physics.quantities import real64
from ...assembly import Alignment, Assembly, Mount


def electron_ionization_source(cell, *, supplies=(), collector=None, collector_frame="active", collector_gap_m=0., downstream=(),
                               shared=(), locks=()):
    """Omit supplies for prescribed incident electrons. Multiple mounts allow independent cathodes."""
    gap = real64(collector_gap_m)
    if gap < 0 or (collector is None and gap):
        raise ValueError("Specify a nonnegative gap to an installed collector")
    mounts = [Mount("cell", cell), *supplies]
    if collector is not None:
        pose = Alignment("cell", "exit_face", collector_frame, gap_m=gap, opposed=True, roll_rad=pi)
        mounts.append(Mount("collector", collector, pose))
    return Assembly((*mounts, *downstream), shared=shared, locks=locks)


def upstream_gun(gun, exit_frame, *, gap_m):
    """Keep the named exit datum upstream of the cell's external face."""
    distance = real64(gap_m)
    if distance < 0:
        raise ValueError("Negative gun separation")
    return Mount("gun", gun, Alignment("cell", "entrance_face", exit_frame, gap_m=-distance))
