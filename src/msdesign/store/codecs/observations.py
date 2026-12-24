"""Save population and events of one result in two Parquet tables."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from ...geometry.shapes import ObservationPlane
from ...particles.release import ParticleRelease
from ...physics.species import Species
from ...tracing.motion import MotionOrigin
from ...tracing.observations import Observation, resolve_plane_index
from ...tracing.terminal import BoundaryEvent, State, TrackEnd
from .births import birth_columns, units
from .tables import particle_columns, read_matching, vector_column

_FORMAT_VERSION = 5  # Source kind, reference role and weight basis travel with both tables.
_METADATA = b"msdesign.observations"


class ObservationCoverageMismatch(ValueError):
    """Matching observation exists but planes or coverage differ."""


def _location(work, planes, method):
    spec = json.dumps([method, [asdict(p) for p in planes]], sort_keys=True, allow_nan=False)
    variant = sha256(spec.encode()).hexdigest()[:20]
    return work.parent / "observations" / f"{work.name}-{variant}"


def find_observations(work, source, planes, method):
    path = _location(work, planes, method)
    if path.exists():
        version, _, obs = read_observations(path, attempt=work.name, source=source,
                                             planes=planes, method=method, with_version=True)
        return version, path, obs
    return None


def publish_observations(work, source, obs, *, replace=True):
    """Stage both tables before moving any previous, incomplete observation aside."""
    path = _location(work, obs.planes, obs.method)
    if path.parent.resolve() != path.parent.absolute():
        raise ValueError("Linked observation directory")
    if not replace and path.exists():
        raise ValueError("Preserve registered observations, use a distinct extraction")
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(uuid4().hex)
    version = write_observations(tmp, source, obs, attempt=work.name)
    prior = path.with_name(path.name + ".invalid-" + tmp.name)
    if replace and path.exists():
        path.rename(prior)
    try:
        tmp.rename(path)
    except OSError:
        if prior.exists() and not path.exists():
            prior.rename(path)
        raise
    return version, (path/"particles.parquet", path/"events.parquet")


def _table(pa, role, meta, columns, types):
    schema = pa.schema(zip(columns, types), metadata={
        _METADATA: json.dumps({**meta, "role": role}).encode("utf-8")
    })
    return pa.Table.from_pydict(columns, schema=schema)


def write_observations(path, source, obs, *, attempt=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    obs.source.require_same_births(source)
    if obs.origin is not None and obs.origin.trial is not None:
        if attempt is not None and obs.origin.trial != attempt:
            raise ValueError("Observation differs from original trial")
        attempt = obs.origin.trial
    metadata = {
        "result_id": uuid4().hex,
        "attempt": attempt,
        "version": _FORMAT_VERSION,
        "units": units(source.description) | {"stop_s": "s"},
        "clock": "experiment",
        "species": asdict(source.species),
        "release": source.description,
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
        **birth_columns(pa, source),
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
        "position_m": vector_column(pa, obs.position_m),
        "velocity_m_s": vector_column(pa, obs.velocity_m_s),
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
    return metadata["result_id"]


def _read(pq, file, role, *, plane_index=None):
    with pq.ParquetFile(file, pre_buffer=False) as reader:
        metadata = json.loads((reader.schema_arrow.metadata or {}).get(_METADATA, "{}"))
        release = metadata.get("release", {})
        if (metadata.pop("role", None) != role or metadata.get("version") != _FORMAT_VERSION
                or set(release) != {"cohort", "state_kind", "role", "weight_kind", "weight_basis"}
                or metadata.get("units") != (units(release) | {"stop_s": "s"})
                or metadata.get("clock") != "experiment"
                or not metadata.get("result_id")):
            raise ValueError(f"Unknown table role, version, units or clock in {file.name}")
        data = reader.read(use_threads=False) if plane_index is None else read_matching(
            reader, lambda batch: batch["plane_index"].to_numpy() == plane_index)
        return metadata, particle_columns(data)


def read_observations(path, *, attempt=None, source=None, planes=None, method=None, plane=None, with_version=False):
    """Optionally project one plane. Preserve all births, stops and any recorded selection."""
    import pyarrow.parquet as pq

    directory = Path(path)
    particle_meta, particles = _read(pq, directory / "particles.parquet", "particles")
    if attempt is not None and particle_meta.get("attempt") != attempt:
        raise ValueError("Observation differs from original trial")
    ends = tuple(TrackEnd(pid, reason, complete=complete, stop_s=stop, loss=loss, status=status,
                          boundary=BoundaryEvent(**event) if event is not None else None,
                          last=State(**last) if last is not None else None)
                 for pid, reason, stop, loss, complete, last, status, event in zip(
                     particles["particle_id"], particles.pop("stop_reason"), particles.pop("stop_s"),
                     particles.pop("loss"), particles.pop("complete"), particles.pop("last"),
                     particles.pop("status"), particles.pop("boundary"), strict=True))
    stored = ParticleRelease(species=Species(**particle_meta["species"]),
                             **particle_meta["release"], **particles)
    if source is None:
        source = stored
    else:
        stored.require_same_births(source)
    spec = particle_meta["observation"].copy()
    spec["planes"] = [ObservationPlane(**p) for p in spec["planes"]]
    index = None
    if plane is not None:
        index = resolve_plane_index(spec["planes"], plane)
        if planes is not None or spec["selected_plane"] not in (None, index):
            raise ObservationCoverageMismatch("Cannot change plane selection or claim full coverage")
        spec["selected_plane"] = index
    event_meta, events = _read(pq, directory / "events.parquet", "events", plane_index=index)
    if particle_meta != event_meta:
        raise ValueError("Population and events differ in result or metadata")
    trial = particle_meta["attempt"]
    obs = Observation(**spec, **events, ends=ends, source=source,
                      origin=MotionOrigin(source, trial) if trial is not None else None)
    if method is not None and method != obs.method:
        raise ValueError("Event extraction method mismatch")
    if planes is not None and not obs.covers(planes):
        raise ObservationCoverageMismatch("Plane or coverage mismatch")
    return (particle_meta["result_id"], source, obs) if with_version else (source, obs)
