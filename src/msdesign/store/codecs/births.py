"""Optional Parquet snapshots. Ordinary generation and tracing never call this codec."""

from dataclasses import asdict, fields

from ...particles.provenance import Production, Resampling, validate_production
from ...particles.release import ParticleRelease, named_groups
from ...physics.species import Species
from .tables import particle_columns, read_particle_table, vector_column, write_particle_table


def units(release):
    return {"position_m": "m", "velocity_m_s": "m/s", "time_s": "s", "mass_kg": "kg",
            "charge_c": "C", "weight": "1/s" if release["weight_kind"] == "rate" else "1"}


def birth_columns(pa, source):
    return dict(particle_id=pa.array(source.particle_id), weight=pa.array(source.weight),
                time_s=pa.array(source.time_s), position_m=vector_column(pa, source.position_m),
                velocity_m_s=vector_column(pa, source.velocity_m_s))


def write_births(path, source, *, frame, basis):
    """Write one release or the complete sample-to-original mapping for a resampling."""
    import pyarrow as pa

    if any(type(x) is not str or not x.strip() for x in (frame, basis)):
        raise ValueError("Specify birth frame and generation or import basis")
    mapping = source if isinstance(source, Resampling) else None
    if mapping is not None:
        source = mapping.sample
    elif source.state_kind == "resample":
        raise ValueError("Resampling requires original row mapping")
    cols = birth_columns(pa, source)
    if mapping is not None:
        cols["original_id"] = mapping.original_ids
    write_particle_table(path, pa.table(cols), "births", species=asdict(source.species), release=source.description,
           units=units(source.description), frame=frame, basis=basis, digest=source.birth_digest,
           original=mapping.original.birth_digest if mapping else None)


def read_births(path, *, original=None):
    """Return (release or Resampling, frame, basis). Resolve statistical copies explicitly."""
    table, m = read_particle_table(path, "births")
    cols = particle_columns(table)
    parents = cols.pop("original_id", None)
    source = ParticleRelease(Species(**m["species"]), **m["release"], **cols)
    if (m["units"] != units(source.description) or m["digest"] != source.birth_digest
            or not m["frame"].strip() or not m["basis"].strip()):
        raise ValueError("Birth record and description differ")
    if m["original"] is not None or parents is not None or source.state_kind == "resample":
        if original is None or original.birth_digest != m["original"] or parents is None:
            raise ValueError("Missing original resampling population")
        source = Resampling(original, source, parents)
    return source, m["frame"], m["basis"]


def _bindings(releases):
    return {name: g.birth_digest for name, g in named_groups(releases).items()}


def write_production(path, releases, events):
    import pyarrow as pa

    releases, events = tuple(releases), tuple(events)
    validate_production(releases, events)
    key = pa.struct([("scope", pa.string()), ("number", pa.int64())])
    types = (key, pa.string(), pa.float64(), pa.list_(pa.float64(), 3), pa.list_(key), pa.list_(key))
    table = pa.table({f.name: pa.array([getattr(e, f.name) for e in events], type=t)
                      for f, t in zip(fields(Production), types, strict=True)})
    write_particle_table(path, table, "production", bindings=_bindings(releases), units={"time_s": "s", "position_m": "m"})


def read_production(path, releases):
    releases = tuple(releases)
    table, m = read_particle_table(path, "production")
    if m["bindings"] != _bindings(releases) or m["units"] != {"time_s": "s", "position_m": "m"}:
        raise ValueError("Production version or units differ from birth")

    def key(k):
        return k["scope"], k["number"]

    events = tuple(Production(key(e["event"]), e["model"], e["time_s"], e["position_m"],
                              tuple(map(key, e["parents"])), tuple(map(key, e["products"])))
                   for e in table.to_pylist())
    validate_production(releases, events)
    return events
