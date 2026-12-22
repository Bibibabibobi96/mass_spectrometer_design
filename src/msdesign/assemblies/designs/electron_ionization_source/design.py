"""Continuous experiment in the cell frame. Children are installed once."""
from ....geometry.placement import Placement, align
from ....physics.quantities import real64
from ...assembly import Assembly, Mount


def electron_ionization_source(cell, *, supplies=(), collector=None, collector_gap_m=0., downstream=(),
                               shared=(), locks=()):
    """Omit supplies for prescribed incident electrons. Multiple mounts allow independent cathodes."""
    gap = real64(collector_gap_m)
    if gap < 0 or (collector is None and gap):
        raise ValueError("Specify a nonnegative gap to an installed collector")
    mounts = [*supplies, Mount("cell", cell)]
    if collector is not None:
        facing = Placement(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
        pose = align(facing, cell.exit_face, gap_m=gap)
        mounts.append(Mount("collector", collector, pose))
    return Assembly((*mounts, *downstream), shared=shared, locks=locks)


def upstream_gun(gun, exit_frame, cell, *, gap_m):
    """Align the supplied exit datum, leaving room before the actual upstream face."""
    distance = real64(gap_m)
    if distance < 0:
        raise ValueError("Negative gun separation")
    return Mount("gun", gun, align(exit_frame, cell.entrance_face, gap_m=-distance))
