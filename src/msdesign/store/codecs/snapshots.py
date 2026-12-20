"""Candidate instants on an existing release. Position-only reads skip the velocity column."""

import numpy as np

from ...physics.quantities import array64
from ...tracing.motion import MotionOrigin
from ...tracing.snapshots import Snapshots
from .tables import MOTION_ROWS, motion_binding, read_particle_table, vector_column, vectors, write_particle_table


def write_snapshots(path, snapshots, *, frame, basis):
    """Persist only requested times. Bind the birth table and original measurement explicitly."""
    import pyarrow as pa

    n = len(snapshots.particle_ids)
    if not n:
        raise ValueError("Cannot save snapshots of empty population")

    def batches():
        width = max(1, MOTION_ROWS // n)
        for start in range(0, len(snapshots.time_s), width):
            sl = slice(start, start+width)
            times = snapshots.time_s[sl]
            data = dict(time_s=np.repeat(times, n), particle_id=np.tile(snapshots.particle_ids, len(times)),
                        status=snapshots.status[sl].ravel())
            data["interpolated"] = (np.zeros(len(times)*n, dtype=bool) if snapshots.interpolated is None
                                    else snapshots.interpolated[sl].ravel())
            for name in ("position_m", "velocity_m_s"):
                values = getattr(snapshots, name)
                if values is not None:
                    data[name] = vector_column(pa, values[sl])
            yield pa.table(data)

    write_particle_table(path, batches(), "snapshots", version=4, times=len(snapshots.time_s),
                         evaluation=snapshots.evaluation,
                         trial=None if snapshots.origin is None else snapshots.origin.trial,
                         velocity_side=snapshots.velocity_side,
                         **motion_binding(snapshots.source, snapshots.ends, frame, basis))


def read_snapshots(path, source, *, frame, basis, ends=None, quantities, times_s=None):
    """Require the original stops if present. Never reconstruct lost particles from NaNs."""
    if quantities not in ("position", "state"):
        raise ValueError("Specify position or state")
    columns = ["time_s", "particle_id", "status", "position_m", "interpolated"]
    if quantities == "state":
        columns.append("velocity_m_s")
    select = None
    if times_s is not None:
        times_s = array64(times_s)
        if times_s.ndim != 1 or not times_s.size or np.any(np.diff(times_s) <= 0):
            raise ValueError("Specify increasing snapshot times")
        select = "time_s", times_s
    ends = None if ends is None else tuple(ends)
    table, m = read_particle_table(path, "snapshots", version=4, columns=columns, select=select,
                                   expected=motion_binding(source, ends, frame, basis))
    shape = m["times"] if times_s is None else len(times_s), len(source.particle_id)
    if not shape[1] or len(table) != shape[0]*shape[1]:
        raise ValueError("Incomplete snapshot time or population coverage")

    def vector(name):
        return vectors(table[name]).reshape(*shape, 3)

    t = table["time_s"].to_numpy().reshape(shape)
    ids = table["particle_id"].to_numpy().reshape(shape)
    if (np.any(t != t[:, :1]) or np.any(ids != ids[:1])
            or times_s is not None and not np.array_equal(t[:, 0], times_s)):
        raise ValueError("Incomplete particle mapping per snapshot")
    velocity = {}
    if quantities == "state":
        velocity = dict(velocity_m_s=vector("velocity_m_s"), velocity_side=m["velocity_side"])
    mask = table["interpolated"].to_numpy().reshape(shape)
    result = Snapshots(source, t[:, 0], ids[0], vector("position_m"), ends,
                       evaluation=m["evaluation"], interpolated=mask if mask.any() else None,
                       origin=MotionOrigin(source, m["trial"]), **velocity)
    if not np.array_equal(table["status"].to_numpy(), result.status.ravel()):
        raise ValueError("Missing or lost snapshot status inconsistent with evidence")
    return result
