"""Candidate instants on an existing release. Position-only reads skip the velocity column."""

import numpy as np

from ...tracing.snapshots import Snapshots
from .tables import read_particle_table, write_particle_table


_UNITS = {"position_m": "m", "velocity_m_s": "m/s", "time_s": "s"}


def write_snapshots(path, snapshots, *, frame, basis):
    """Persist only requested times. Bind the birth table and original measurement explicitly."""
    import pyarrow as pa

    if not all(isinstance(s, str) and s.strip() for s in (frame, basis)):
        raise ValueError("须指定快照坐标系和来源")
    n = len(snapshots.particle_ids)
    if not n:
        raise ValueError("空母群没有逐粒子快照可保存")
    data = dict(time_s=np.repeat(snapshots.time_s, n),
                particle_id=np.tile(snapshots.particle_ids, len(snapshots.time_s)),
                status=snapshots.status.ravel())
    for name in ("position_m", "velocity_m_s"):
        values = getattr(snapshots, name)
        if values is not None:
            data[name] = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 3)
    write_particle_table(path, pa.table(data), "snapshots", frame=frame, basis=basis,
                         source=snapshots.source.birth_digest, units=_UNITS, times=len(snapshots.time_s),
                         velocity_side=snapshots.velocity_side, has_ends=snapshots.ends is not None)


def read_snapshots(path, source, *, frame, basis, ends=None, quantities):
    """Require the original stops if present. Never reconstruct lost particles from NaNs."""
    if quantities not in ("position", "state"):
        raise ValueError("须指定 position 或 state")
    columns = ["time_s", "particle_id", "status", "position_m"]
    if quantities == "state":
        columns.append("velocity_m_s")
    table, m = read_particle_table(path, "snapshots", columns=columns)
    shape = m["times"], len(source.particle_id)
    if (m["units"] != _UNITS or m["frame"] != frame or m["basis"] != basis or m["source"] != source.birth_digest
            or m["has_ends"] != (ends is not None) or len(table) != shape[0]*shape[1]):
        raise ValueError("快照与坐标系、来源、母群、终态或采样范围不符")

    def vector(name):
        return table[name].combine_chunks().flatten().to_numpy().reshape(*shape, 3)

    t = table["time_s"].to_numpy().reshape(shape)
    ids = table["particle_id"].to_numpy().reshape(shape)
    if np.any(t != t[:, :1]) or np.any(ids != ids[:1]):
        raise ValueError("快照各时刻的粒子对应不完整")
    velocity = {}
    if quantities == "state":
        velocity = dict(velocity_m_s=vector("velocity_m_s"), velocity_side=m["velocity_side"])
    result = Snapshots(source, t[:, 0], ids[0], vector("position_m"), ends, **velocity)
    if not np.array_equal(table["status"].to_numpy(), result.status.ravel()):
        raise ValueError("快照缺测或损失状态与所给证据不符")
    return result
