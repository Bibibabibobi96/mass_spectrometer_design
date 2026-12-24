"""Common metadata for typed particle tables on the experiment clock."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


MOTION_ROWS = 8192


def particle_bytes(*, births=0, samples=0, events=0, ends=0):
    """Fixed numeric payload and Parquet planning estimate including variable terminal evidence."""
    if any(type(n) is not int or n < 0 for n in (births, samples, events, ends)):
        raise ValueError("Expected nonnegative record counts")
    raw = 72*(births+samples)+88*events+8*ends
    groups = (samples+MOTION_ROWS-1)//MOTION_ROWS
    return raw, raw + raw//4 + 512*ends + (groups+1)*(16 << 10)


def vector_column(pa, values):
    return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 3)


def vectors(column):
    """No Python row objects. NaNs are measured gaps, a null vector has no defined meaning."""
    import pyarrow as pa

    if column.type != pa.list_(pa.float64(), 3) or column.null_count:
        raise ValueError("Expected complete float64 observation triples")
    data = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
    values = data.flatten()
    if values.null_count:
        raise ValueError("Null observation component")
    return values.to_numpy().reshape(-1, 3)


def particle_columns(table):
    import pyarrow as pa

    result = {}
    for name in table.column_names:
        column = table[name]
        if name in ("position_m", "velocity_m_s"):
            result[name] = vectors(column)
        elif not column.null_count and column.type in (pa.int64(), pa.float64()):
            result[name] = column.to_numpy()
        else:
            result[name] = column.to_pylist()
    return result


def read_archived_columns(path, columns):
    """Project a frozen external table. The caller supplies its historical column meanings."""
    import pyarrow.parquet as pq

    columns = list(columns)
    with pq.ParquetFile(path, pre_buffer=False) as file:
        if not columns or not set(columns) <= set(file.schema_arrow.names):
            raise ValueError("Missing historical columns")
        return file.read(columns=columns, use_threads=False).to_pydict()


def motion_binding(source, ends, frame, basis):
    if not all(isinstance(s, str) and s.strip() for s in (frame, basis)):
        raise ValueError("Specify frame and source")
    signature = None
    if ends is not None:
        h = sha256()
        for end in ends:
            row = json.dumps(asdict(end), sort_keys=True, separators=(",", ":"), allow_nan=False)
            h.update(row.encode() + b"\n")
        signature = h.hexdigest()
    return dict(source=source.birth_digest, ends=signature, frame=frame, basis=basis,
                units={"position_m": "m", "velocity_m_s": "m/s", "time_s": "s"})


def write_particle_table(path, table, kind, *, version=1, **metadata):
    import pyarrow as pa
    import pyarrow.parquet as pq

    header = dict(kind=kind, version=version, clock="experiment", **metadata)
    batches = iter((table,) if isinstance(table, pa.Table) else table)
    first = next(batches)
    schema = first.schema.with_metadata({b"msdesign": json.dumps(header).encode()})
    with Path(path).open("xb") as f:
        with pq.ParquetWriter(f, schema, compression="zstd", use_dictionary=["particle_id", "status"]) as writer:
            writer.write_table(first)
            for batch in batches:
                writer.write_table(batch)


def read_matching(reader, mask, *, groups=None, columns=None):
    """Discard out-of-scope rows before joining batches. Keep file order and empty schemas."""
    import pyarrow as pa

    parts = []
    for batch in reader.iter_batches(batch_size=MOTION_ROWS, row_groups=groups, columns=columns, use_threads=False):
        keep = mask(batch)
        if keep.any():
            parts.append(batch if keep.all() else batch.filter(keep))
    return pa.Table.from_batches(parts) if parts else reader.read_row_groups([], columns=columns, use_threads=False)


def read_particle_table(path, kind, *, version=1, columns=None, expected=None, select=None, window_s=None):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path, pre_buffer=False) as file:
        if columns is not None and not set(columns) <= set(file.schema_arrow.names):
            raise ValueError("Missing particle observation columns")
        m = json.loads((file.schema_arrow.metadata or {}).get(b"msdesign", "{}"))
        if m.get("kind") != kind or m.get("version") != version or m.get("clock") != "experiment":
            raise ValueError("Particle role, version or clock mismatch")
        if expected and any(k not in m or m[k] != v for k, v in expected.items()):
            raise ValueError("Frame, source, population, termination or unit mismatch")
        if select is None:
            if window_s is not None:
                raise ValueError("Time window requires particle selection")
            return file.read(columns=columns, use_threads=False), m
        # Both motion tables have a sorted, scalar first column. Statistics only prune groups.
        key, values = select
        if file.schema.column(0).path != key:
            raise ValueError("Particle table first index mismatch")
        groups = []
        time_col = file.schema.names.index("time_s") if window_s is not None else None
        for i in range(file.num_row_groups):
            group = file.metadata.row_group(i)
            if window_s is not None:
                ts = group.column(time_col).statistics
                if ts and ts.has_min_max and (ts.max < window_s[0] or ts.min > window_s[1]):
                    continue
            stats = group.column(0).statistics
            if (not stats or not stats.has_min_max or
                    np.searchsorted(values, stats.min) < np.searchsorted(values, stats.max, side="right")):
                groups.append(i)

        def matching(data):
            mask = np.isin(data[key].to_numpy(), values)
            if window_s is not None:
                t = data["time_s"].to_numpy()
                mask &= (window_s[0] <= t) & (t <= window_s[1])
            return mask

        return read_matching(file, matching, groups=groups, columns=columns), m
