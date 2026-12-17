"""将同一结果的母群和事件分别存入两个 Parquet 表。"""

from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..geometry.shapes import ObservationPlane
from ..particles.release import ParticleRelease
from ..physics.species import Species
from ..tracing.observations import Observation

_UNITS = {"position_m": "m", "velocity_m_s": "m/s", "time_s": "s",
          "mass_kg": "kg", "charge_c": "C", "weight": "1"}
_FORMAT_VERSION = 2  # Oriented 3D planes, including the first axis of rectangular apertures.
_METADATA = b"msdesign.observations"
_VECTOR_COLUMNS = ("position_m", "velocity_m_s")


class ObservationCoverageMismatch(ValueError):
    """已读到配套观测，但观测面或覆盖范围不满足请求。"""


def _table(pa, role, meta, columns, types):
    schema = pa.schema(zip(columns, types), metadata={
        _METADATA: json.dumps({**meta, "role": role}).encode("utf-8")
    })
    return pa.Table.from_pydict(columns, schema=schema)


def write_observations(path, source, obs, *, attempt=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    obs.source.require_same_births(source)
    metadata = {
        "result_id": uuid4().hex,
        "attempt": attempt,
        "version": _FORMAT_VERSION,
        "units": _UNITS,
        "clock": "experiment",
        "species": asdict(source.species),
        "cohort": source.cohort,
        "observation": {
            "planes": [asdict(plane) for plane in obs.planes],
            "directions": obs.directions,
            "complete": obs.complete,
            "selected_plane": obs.selected_plane,
            "selected_direction": obs.selected_direction,
            "selected_crossing": obs.selected_crossing,
            "method": obs.method,
        },
    }
    integers, floats, vectors = pa.int64(), pa.float64(), pa.list_(pa.float64(), 3)
    particles = _table(pa, "particles", metadata, {
        "particle_id": source.particle_id,
        "weight": source.weight,
        "time_s": source.time_s,
        "position_m": source.position_m.tolist(),
        "velocity_m_s": source.velocity_m_s.tolist(),
        "terminal_reason": [reason.value for reason in obs.terminal_reason],
    }, (integers, floats, floats, vectors, vectors, pa.string()))
    events = _table(pa, "events", metadata, {
        "particle_id": obs.particle_id,
        "time_s": obs.time_s,
        "position_m": obs.position_m.tolist(),
        "velocity_m_s": obs.velocity_m_s.tolist(),
        "plane_index": obs.plane_index,
        "direction": obs.direction,
        "crossing": obs.crossing,
    }, (integers, floats, vectors, vectors, integers, integers, integers))
    directory = Path(path)
    directory.mkdir()
    try:
        pq.write_table(particles, directory / "particles.parquet")
        pq.write_table(events, directory / "events.parquet")
    except BaseException:
        for name in ("particles.parquet", "events.parquet"):
            (directory / name).unlink(missing_ok=True)
        directory.rmdir()
        raise


def _read(pq, file, role):
    table = pq.ParquetFile(file).read()
    metadata = json.loads((table.schema.metadata or {}).get(_METADATA, "{}"))
    if (metadata.pop("role", None) != role or metadata.get("version") != _FORMAT_VERSION
            or metadata.get("units") != _UNITS or metadata.get("clock") != "experiment"
            or not metadata.get("result_id")):
        raise ValueError(f"无法识别观测表的角色、版本、单位或时钟：{file.name}")
    columns = table.to_pydict()
    for column in _VECTOR_COLUMNS:
        columns[column] = np.asarray(columns[column], dtype=np.float64).reshape(-1, 3)
    return metadata, columns


def read_observations(path, *, attempt=None, source=None, planes=None, method=None):
    import pyarrow.parquet as pq

    directory = Path(path)
    particle_meta, particles = _read(pq, directory / "particles.parquet", "particles")
    event_meta, events = _read(pq, directory / "events.parquet", "events")
    if particle_meta != event_meta:
        raise ValueError("母群和事件表来自不同结果或元数据不一致")
    if attempt is not None and particle_meta.get("attempt") != attempt:
        raise ValueError("观测与原始试次不符")
    terminal = particles.pop("terminal_reason")
    stored = ParticleRelease(species=Species(**particle_meta["species"]),
                             cohort=particle_meta.get("cohort"), **particles)
    if source is None:
        source = stored
    else:
        stored.require_same_births(source)
    spec = particle_meta["observation"]
    spec["planes"] = [ObservationPlane(**plane) for plane in spec["planes"]]
    obs = Observation(**spec, **events, terminal_reason=terminal, source=source)
    if method is not None and method != obs.method:
        raise ValueError("事件提取方法不符")
    if planes is not None and (obs.planes != tuple(planes) or obs.directions != (-1, 1)
            or not obs.complete or any(x is not None for x in
            (obs.selected_plane, obs.selected_direction, obs.selected_crossing))):
        raise ObservationCoverageMismatch("观测面或覆盖范围不符")
    return source, obs
