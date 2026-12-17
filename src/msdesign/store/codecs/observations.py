"""将同一结果的母群和事件分别存入两个 Parquet 表。"""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from ...geometry.shapes import ObservationPlane
from ...particles.release import ParticleRelease
from ...physics.species import Species
from ...tracing.observations import Observation
from ...tracing.terminal import BoundaryEvent, State, TrackEnd

_UNITS = {"position_m": "m", "velocity_m_s": "m/s", "time_s": "s", "stop_s": "s",
          "mass_kg": "kg", "charge_c": "C", "weight": "1"}
_FORMAT_VERSION = 4  # Status and last witnessed boundary survive offline selection.
_METADATA = b"msdesign.observations"
_VECTOR_COLUMNS = ("position_m", "velocity_m_s")


class ObservationCoverageMismatch(ValueError):
    """已读到配套观测，但观测面或覆盖范围不满足请求。"""


def _location(work, planes, method):
    spec = json.dumps([method, [asdict(p) for p in planes]], sort_keys=True, allow_nan=False)
    variant = sha256(spec.encode()).hexdigest()[:20]
    return work.parent / "observations" / f"{work.name}-{variant}"


def find_observations(work, source, planes, method):
    path = _location(work, planes, method)
    if path.exists():
        return read_observations(path, attempt=work.name, source=source, planes=planes, method=method)[1]
    return None


def publish_observations(work, source, planes, obs):
    """Stage both tables before moving any previous, incomplete observation aside."""
    path = _location(work, planes, obs.method)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(uuid4().hex)
    write_observations(tmp, source, obs, attempt=work.name)
    prior = path.with_name(path.name + ".invalid-" + tmp.name)
    if path.exists():
        path.rename(prior)
    try:
        tmp.rename(path)
    except OSError:
        if prior.exists() and not path.exists():
            prior.rename(path)
        raise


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
            "selected_plane": obs.selected_plane,
            "selected_direction": obs.selected_direction,
            "selected_crossing": obs.selected_crossing,
            "method": obs.method,
        },
    }
    integers, floats, vectors = pa.int64(), pa.float64(), pa.list_(pa.float64(), 3)
    last_state = pa.struct([("time_s", floats), ("position_m", pa.list_(floats)),
                            ("velocity_m_s", pa.list_(floats))])
    boundary = pa.struct([("time_s", floats), ("kind", pa.string()), ("basis", pa.string()),
                          ("target", pa.list_(pa.string())), ("reflected", pa.bool_())])
    particles = _table(pa, "particles", metadata, {
        "particle_id": source.particle_id,
        "weight": source.weight,
        "time_s": source.time_s,
        "position_m": source.position_m.tolist(),
        "velocity_m_s": source.velocity_m_s.tolist(),
        "stop_reason": [end.reason.value for end in obs.ends],
        "stop_s": [end.stop_s for end in obs.ends],
        "loss": [None if end.loss is None else end.loss.value for end in obs.ends],
        "complete": [end.complete for end in obs.ends],
        "last": [None if end.last is None else asdict(end.last) for end in obs.ends],
        "status": [end.status.value for end in obs.ends],
        "boundary": [None if end.boundary is None else asdict(end.boundary) for end in obs.ends],
    }, (integers, floats, floats, vectors, vectors, pa.string(), floats, pa.string(), pa.bool_(), last_state,
        pa.string(), boundary))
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
    ends = tuple(TrackEnd(pid, reason, complete=complete, stop_s=stop, loss=loss, status=status,
                          boundary=BoundaryEvent(**event) if event is not None else None,
                          last=State(**last) if last is not None else None)
                 for pid, reason, stop, loss, complete, last, status, event in zip(
                     particles["particle_id"], particles.pop("stop_reason"), particles.pop("stop_s"),
                     particles.pop("loss"), particles.pop("complete"), particles.pop("last"),
                     particles.pop("status"), particles.pop("boundary"), strict=True))
    stored = ParticleRelease(species=Species(**particle_meta["species"]),
                             cohort=particle_meta.get("cohort"), **particles)
    if source is None:
        source = stored
    else:
        stored.require_same_births(source)
    spec = particle_meta["observation"]
    spec["planes"] = [ObservationPlane(**plane) for plane in spec["planes"]]
    obs = Observation(**spec, **events, ends=ends, source=source)
    if method is not None and method != obs.method:
        raise ValueError("事件提取方法不符")
    if planes is not None and not obs.covers(planes):
        raise ObservationCoverageMismatch("观测面或覆盖范围不符")
    return source, obs
