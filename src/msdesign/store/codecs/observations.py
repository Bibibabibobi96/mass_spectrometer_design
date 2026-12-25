"""Save population and events of one result in two Parquet tables."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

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
_PARTICLES, _EVENTS = "particles.parquet", "events.parquet"


def observation_files(folder):
    """The same file groups govern publication and independent reading."""
    particles = folder / _PARTICLES
    return {"observations": (particles, folder / _EVENTS), "ends": (particles,)}


class ObservationCoverageMismatch(ValueError):
    """Matching observation exists but planes or coverage differ."""


def _location(work, planes, method):
    spec = json.dumps([method, [asdict(p) for p in planes]], sort_keys=True, allow_nan=False)
    variant = sha256(spec.encode()).hexdigest()[:20]
    return work.parent / "observations" / f"{work.name}-{variant}"


def observation_members(work, planes, method):
    """Inspect only paired-table metadata for this motion. Exact requests have priority."""
    import pyarrow.parquet as pq

    exact = _location(work, planes, method)
    if exact.is_dir():
        yield exact, planes
        return
    matches = []
    for folder in exact.parent.glob(f"{work.name}-*"):
        if len(folder.name) != len(exact.name) or not (folder/_EVENTS).is_file():
            continue
        meta = json.loads(pq.read_schema(folder/_EVENTS).metadata[_METADATA])
        spec = meta["observation"]
        if (meta.get("attempt") != work.name or spec["method"] != method
                or any(spec[k] is not None for k in ("selected_plane", "selected_direction", "selected_crossing"))):
            continue
        recorded = tuple(ObservationPlane(**p) for p in spec["planes"])
        if folder == _location(work, recorded, method) and (not planes or set(recorded).intersection(planes)):
            matches.append((folder, recorded))
    yield from sorted(matches, key=lambda r: (-len(set(planes).intersection(r[1])), len(r[1]), r[0]))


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
    return version, tuple((role, None, paths) for role, paths in observation_files(path).items())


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
        pq.write_table(particles, directory / _PARTICLES, compression="zstd")
        pq.write_table(events, directory / _EVENTS, compression="zstd")
    except BaseException:
        for name in (_PARTICLES, _EVENTS):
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
        if plane_index is None:
            data = reader.read(use_threads=False)
        elif plane_index == []:
            data = reader.read_row_groups([], use_threads=False)
        else:
            data = read_matching(reader, lambda batch: np.isin(batch["plane_index"].to_numpy(), plane_index))
        return metadata, particle_columns(data)


def read_observations(path, *, attempt=None, source=None, planes=None, method=None, plane=None, with_version=False,
                      members=None, ends_only=False):
    """Optionally project one plane. Preserve all births, stops and any recorded selection."""
    import pyarrow.parquet as pq

    directory = Path(path)
    particle_meta, particles = _read(pq, directory / _PARTICLES, "particles")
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
    trial = particle_meta["attempt"]
    origin = MotionOrigin(source, trial) if trial is not None else None
    if method is not None and method != spec["method"]:
        raise ValueError("Event extraction method mismatch")
    if ends_only:
        if planes or plane is not None or members is not None:
            raise ObservationCoverageMismatch("Terminal evidence does not include plane crossings")
        obs = Observation.from_ends(source, ends, method=spec["method"], origin=origin)
        return (particle_meta["result_id"], source, obs) if with_version else (source, obs)
    spec["planes"] = [ObservationPlane(**p) for p in spec["planes"]]
    index = None
    if plane is not None:
        index = resolve_plane_index(spec["planes"], plane)
        if planes is not None or spec["selected_plane"] not in (None, index):
            raise ObservationCoverageMismatch("Cannot change plane selection or claim full coverage")
        spec["selected_plane"] = index
    if members is not None:
        if (plane is not None or planes is not None and spec["planes"] != list(planes)
                or any(spec[k] is not None for k in ("selected_plane", "selected_direction", "selected_crossing"))
                or spec["planes"] and set(spec["directions"]) != {-1, 1}):
            raise ObservationCoverageMismatch("Require unfiltered plane members")
        if planes is None:
            # Multiple registered pairs can contribute disjoint parts of one request.
            members = tuple(p for p in members if p in spec["planes"])
        index = [spec["planes"].index(p) for p in members]
        spec.update(planes=members, directions=spec["directions"] if members else ())
        planes = members
    event_meta, events = _read(pq, directory / _EVENTS, "events", plane_index=index)
    if members is not None and index:
        mapping = np.empty(max(index)+1, dtype=np.int64)
        mapping[index] = np.arange(len(index))
        events["plane_index"] = mapping[events["plane_index"]]
        if index != sorted(index):
            rows = source.rows_for(events["particle_id"], coverage="events")
            order = np.lexsort((events["plane_index"], rows))
            events = {key: data[order] for key, data in events.items()}
    if particle_meta != event_meta:
        raise ValueError("Population and events differ in result or metadata")
    obs = Observation(**spec, **events, ends=ends, source=source, origin=origin)
    if planes is not None and not obs.covers(planes):
        raise ObservationCoverageMismatch("Plane or coverage mismatch")
    return (particle_meta["result_id"], source, obs) if with_version else (source, obs)
