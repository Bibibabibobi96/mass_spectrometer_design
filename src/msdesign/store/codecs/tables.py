"""Common metadata for typed particle tables on the experiment clock."""

import json
from pathlib import Path


def write_particle_table(path, table, kind, **metadata):
    import pyarrow.parquet as pq

    header = dict(kind=kind, version=1, clock="experiment", **metadata)
    with Path(path).open("xb") as f:
        pq.write_table(table.replace_schema_metadata({b"msdesign": json.dumps(header).encode()}), f)


def read_particle_table(path, kind, *, columns=None):
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    if columns is not None and not set(columns) <= set(file.schema_arrow.names):
        raise ValueError("粒子表缺少所需观测列")
    m = json.loads((file.schema_arrow.metadata or {}).get(b"msdesign", "{}"))
    if m.get("kind") != kind or m.get("version") != 1 or m.get("clock") != "experiment":
        raise ValueError("粒子数据的角色、版本或时钟不符")
    return file.read(columns=columns), m
