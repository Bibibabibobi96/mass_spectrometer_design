"""SIMION field and flight identities, commands and workspace files."""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from functools import partial
from hashlib import sha256
from importlib.resources import files
from math import ceil, prod
from pathlib import Path
from textwrap import fill
from types import MappingProxyType
from urllib.parse import quote

import numpy as np

from ...fields.electric import UniformField
from ...fields.response import GridDomain
from ...fields.wiring import channel_key
from ...geometry.electrodes import physical_name
from ...geometry.extent import Extent
from ...invocations.operation import Files, InputFiles, Operation
from ...particles.release import ParticleRelease
from ...physics.quantities import array64, boolean, integer, real64, vector
from ...physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C
from ...tracing.solvers.intersections import ballistic_entries
from ..desktop import BoundFiles, EXCLUSIVE_PROCESSES, desktop_copy, file_stamp
from .evidence import observe, pa_files
from .geometry import GemProjection, numbered_voltages
from .grid import GridProjection, array_spec, grid_problem, owners, profiles
from .gas import HS1
from .regional import region_paths, stage_regions
from .terminal import voltage_nodes
from .windows import TRANSFER, collision_windows, grid_header, install, install_collisions, native_windows
from .voltages import VoltageSettings, voltage_settings
from .inputs import (_BATCH_ARGS, _GEOMETRY_ONLY_PREFIX, _absolute, _number, _resource,
                     _wire, _write, birth_binding, pa_header)


def _command(executable, work, program, config):
    return [str(_absolute(executable)), *_BATCH_ARGS, "lua",
            (work / program).as_posix(), (work / config).as_posix()]


def _family(carrier):
    """Files needed by the native Fast Adjust panel. PA# is only read on contact."""
    if carrier.suffix == ".pa":
        return (carrier,)
    if carrier.suffix != ".pa0":
        raise ValueError("Fly requires plain PA or fully mapped PA0")
    return tuple(sorted(carrier.parent.glob(carrier.stem+".pa[0-9]*")))


def _check_seed(path, slots):
    """Multi-array launches stage a relocatable template with one placeholder per slot."""
    data = path.read_bytes()
    prefix = b"iob_seed_placeholder_"
    if data.count(prefix) != slots or any(
            prefix + f"{i:02d}.pa0".encode("ascii") not in data for i in range(1, slots+1)):
        raise ValueError(f"Expected a SIMION workbench template with {slots} numbered PA placeholders")


def native_inputs(seed_iob, carrier_pa, *, regions=(), identify, watch=None):
    """Include actual response parts, contact surfaces and seeds. Newly present files change identity."""
    carrier = Path(carrier_pa)
    paths = {Path(seed_iob), carrier, *_family(carrier)}
    if carrier.suffix == ".pa0":
        paths.add(carrier.with_suffix(".json"))
    for region in regions:
        paths.update(region_paths(region))
    surfaces = {p.with_suffix(".pa-surf") for p in paths if p.suffix in (".pa", ".pa0")}
    inputs = {str(p.resolve()): identify(p) for p in sorted(paths)}
    for path in sorted(surfaces):
        if watch:
            watch(path)
        inputs[str(path.resolve())] = identify(path) if path.is_file() else None
    if carrier.suffix == ".pa0":
        labels = carrier.with_suffix(".pa#").resolve()
        stamp = watch(labels) if watch else file_stamp(labels)
        if stamp is None:
            raise FileNotFoundError(labels)
        inputs[str(labels)] = stamp
    return inputs


def programs(regional=False, *, watch=None):
    names = ("flight.lua","voltage_helpers.lua","launch.lua") + (("regional.lua",) if regional else ())
    if watch:
        for name in names:
            watch(files(__package__).joinpath(name))
    return {name:sha256(files(__package__).joinpath(name).read_bytes()).hexdigest() for name in names}


def sweep_inputs(inputs: InputFiles, seed_iob, field, *, executable, executable_identity):
    """Bind the fixed inputs once for a scan on one published response."""
    bound = BoundFiles(inputs.identify)
    if bound.identify(executable) != executable_identity:
        raise ValueError("Scan program changed")
    return dict(seed_iob=seed_iob, carrier_pa=field, executable=executable, executable_identity=executable_identity,
                dependencies=native_inputs(seed_iob, field, identify=bound.identify, watch=bound.watch),
                program_ids=programs(), _fixed=bound)


def _magnet(field):
    if type(field) is UniformField and field.value.electric_v_m is None:
        return dict(uniform_t=field.value.magnetic_t)
    if (type(field) is GridDomain and field.magnetic_t is not None
            and not field.solids and np.isfinite(field.magnetic_t).all()):
        return dict(axes_m=field.axes_m, origin_m=field.placement.translation_m,
                    rotation=field.placement.rotation, local_t=field.magnetic_t)
    raise ValueError("Specify uniform magnetic field or complete 3D magnetic map without embedded solids")


def _encode(value):
    if isinstance(value, MappingProxyType):
        return dict(value)
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuf":
            raise ValueError("SIMION requires real arrays")
        return {"dtype": value.dtype.str, "shape": value.shape, "values": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, VoltageSettings):
        key = (value.fast_adjust_v, sorted(value.inputs.items()), value.breaks_s, value.program)
        wiring = value.drives.wiring
        if wiring is None:
            return key
        # Equal panel values can hide different DC supplies and connections.
        return (*key, [(g, r.offset_v, sorted(r.gains.items())) for g, r in sorted(wiring.rows.items())],
                sorted((k, v) for k, v in value.drives.channels.items() if k not in value.inputs))
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(type(value))


def _digest(values):
    return sha256(json.dumps(values, default=_encode, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def preparation_key(executable, gem_text, voltages, convergence, *, identify):
    problem = ((gem_text.problem, gem_text.origin_m, gem_text.local)
               if isinstance(gem_text, (GridProjection, GemProjection)) else None)
    gem_text, keys, voltages, convergence = _basis_inputs(gem_text, voltages, convergence)
    binary = _absolute(executable)
    return _digest((str(binary), identify(binary), gem_text, problem, keys, voltages, convergence,
                    files(__package__).joinpath("prepare.lua").read_text(encoding="ascii")))


def _hs1_program(hs1, source):
    if type(hs1) is not HS1:
        raise ValueError("Specify official HS1 program and gas settings")
    return hs1.bind(source)


def flight_key(executable, *, seed_iob, carrier_pa, source, dependencies=None,
               identify, executable_identity=None, program_ids=None, _module=None, **conditions):
    if conditions.get("hs1") is not None:
        conditions["hs1_program"] = _digest(_module or _hs1_program(conditions["hs1"], source))
    if conditions.get("magnetic_field") is not None:
        conditions["magnetic_field"] = _magnet(conditions["magnetic_field"])
    if "planes" in conditions:
        raise ValueError("Offline planes belong to extraction only")
    binary = _absolute(executable)
    _validate_modes(conditions.get("voltages_v"), conditions.get("rf"),
                    conditions.get("regional", False), conditions.get("program") is not None)
    if conditions.get("voltages_v") is not None:
        conditions["voltages_v"] = sorted((k, real64(v)) for k, v in conditions["voltages_v"].items())
    if dependencies is None:
        dependencies = native_inputs(seed_iob, carrier_pa, identify=identify,
                                     regions=conditions.get("regions", ()))
    return _digest((binary, executable_identity or identify(binary), _absolute(seed_iob), _absolute(carrier_pa),
                    dependencies, source.birth_digest, conditions,
                    program_ids or programs(conditions.get("regional", False))))


def _basis_inputs(projection, voltages, convergence):
    if isinstance(projection, str):
        if projection.startswith(_GEOMETRY_ONLY_PREFIX):
            raise ValueError(projection.splitlines()[0])
        raise ValueError("Preserve GEM group mapping")
    if isinstance(projection, tuple):
        gem, groups = projection
    else:
        projection.require_field_support()
        gem, groups = projection.gem, projection.groups
    if gem.startswith(_GEOMETRY_ONLY_PREFIX):
        raise ValueError(gem.splitlines()[0])
    values = numbered_voltages(groups, voltages)
    convergence = real64(convergence)
    if not 1e-7 <= convergence <= 1:
        raise ValueError("Refine voltage must be within [1e-7, 1] V")
    return gem, sorted(groups, key=groups.get), values, convergence


def _validate_modes(voltages, rf, regional, driven=False):
    boolean(regional)
    if voltages is not None:
        if not isinstance(voltages, Mapping) or not voltages:
            raise ValueError("Static adjustment requires all named voltages")
        for key, value in voltages.items():
            channel_key(key)
            real64(value)
    if rf is not None:
        raise ValueError("Map RF to physical electrodes via drives")
    if sum((bool(regional), voltages is not None, driven)) > 1:
        raise ValueError("Use regional, static and named drives separately")


def flight_interval(duration_s, max_step_s):
    duration_s, max_step_s = real64(duration_s), real64(max_step_s)
    if not 0 < max_step_s <= duration_s:
        raise ValueError("Positive flight duration and positive step within duration required")
    return duration_s, max_step_s


def _placement(origin_m, scale):
    scale = real64(scale)
    if scale <= 0:
        raise ValueError("Instance scale must be positive")
    return vector(origin_m, 3), scale


def _check_release(source):
    if type(source) is not ParticleRelease or not len(source.particle_id):
        raise ValueError("Native Fly requires independent nonempty single-species population")
    times = np.unique(source.time_s)*1e6
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("SIMION microsecond clock cannot resolve birth time")


def _flight_limits(source, workbench_m, max_steps_per_particle):
    bounds = None
    if workbench_m is not None:
        box = array64(workbench_m)
        if (box.shape != (2, 3) or np.any(box[0] >= box[1])
                or np.any(source.position_m < box[0]) or np.any(source.position_m > box[1])):
            raise ValueError("Specify both workbench corners enclosing all births")
        bounds = dict(zip(("xl", "yl", "zl", "xr", "yr", "zr"), box.ravel()*1e3))
    if max_steps_per_particle is not None and integer(max_steps_per_particle) <= 0:
        raise ValueError("Step budget per particle must be positive")
    return bounds


def _fit_pa(bounds, domain):
    """Snap inward round-off only, in the native mm frame of a 3-D planar PA."""
    with Path(domain["pa"]).open("rb") as stream:
        sym, _, nx, ny, nz, flags, pitch = pa_header(stream)
    if sym != 1 or flags & 7 != domain.get("mirror_x", False) or min(nx, ny, nz) < 2:
        return  # SIMION checks other array symmetries and lower dimensions.
    for axis, lo, count, step in zip("xyz", domain["origin"], (nx, ny, nz), pitch):
        span = (count - 1)*step*domain["scale"]
        hi = lo + span
        if axis == "x" and domain.get("mirror_x"):
            lo -= span
        tolerance = 8*np.spacing(max(abs(lo), abs(hi), span))
        left, right = axis+"l", axis+"r"
        if bounds[left]-lo > tolerance or hi-bounds[right] > tolerance:
            raise ValueError(f"Workbench {axis} does not cover carrier PA")
        bounds[left] = min(bounds[left], lo)
        bounds[right] = max(bounds[right], hi)


def _probes(points):
    xyz = array64(points)
    if xyz.shape != (0,) and (xyz.ndim != 2 or xyz.shape[1] != 3):
        raise ValueError("Expected XYZ sampling coordinates")
    return xyz


def prepare_command(executable, work, gem_text, *, electrode_voltages, convergence=1e-7, parent=None):
    """Prepare independent Refine with numbered array, PA0 and native responses."""
    work = _absolute(work)
    grid = gem_text if isinstance(gem_text, (GridProjection, GemProjection)) and gem_text.problem else None
    gem_text, keys, electrode_voltages, convergence = _basis_inputs(gem_text, electrode_voltages, convergence)
    cfg = dict(gem=(work / "geometry.gem").as_posix(), raw=(work / "field.pa#").as_posix(),
               out=(work / "field.pa0").as_posix(), voltages=electrode_voltages,
               convergence=convergence)
    _write(work / "geometry.gem", gem_text)
    metadata = dict(groups=keys, owners=owners(gem_text))
    if gradients := profiles(gem_text):
        cfg["profiles"] = metadata["profiles"] = gradients
    if grid is not None:
        _, _, shape, pitch = array_spec(grid)
        metadata.update(problem=grid.problem, origin_m=grid.origin_m, pitch_m=pitch,
                        shape=shape, surface=grid.surface)
        if isinstance(grid, GemProjection) and grid.mirror_x:
            metadata["mirror_x"] = True
        if grid.local != (parent is not None):
            raise ValueError("Local solve requires corresponding parent response")
        if parent:
            cfg["parent"] = parent
            metadata.update(parent=parent["path"], transfer=TRANSFER)
    _write(work/"field.json", json.dumps(metadata, allow_nan=False))
    _write(work / "prepare_config.lua", "return " + _wire(cfg) + "\n")
    _resource(work, "prepare.lua")
    return _command(executable, work, "prepare.lua", "prepare_config.lua")


def _electrodes(carrier, family, meta=None):
    if meta is None:
        meta = json.loads(carrier.with_suffix(".json").read_text(encoding="ascii"))
    groups = {channel_key(tuple(key)): i for i, key in enumerate(meta["groups"], 1)}
    if (not groups or len(groups) != len(meta["groups"])
            or set(family) != {carrier.with_suffix(f".pa{i}") for i in range(len(groups)+1)}):
        raise ValueError("Native responses do not match electrode IDs")
    return meta, groups


def _interfaces_mm(owners):
    return {row[0]: row[4][2]*1e3 for row in owners if row[3] == "transparent"}


def _interface_step(limit, maximum, transparent):
    limit = real64(limit)
    if not transparent or not 0 < limit <= maximum:
        raise ValueError("Interface step requires transparent plates and a positive limit within max_step_s")
    return limit


def flight_command(executable, work, *, inputs: InputFiles, seed_iob, carrier_pa, source, duration_s,
                   _mapping=None, _module=None, magnetic_field=None, windows=(), _masks=(), _entries=None,
                   dependencies=None,
                   voltages_v=None, program=None, drive_record=False, origin_m=(0., 0., 0.), scale=1.,
                   max_step_s, probes_m=(), regional=False, regions=(), quality=8, interface_step_s=None,
                   workbench_m=None, max_steps_per_particle=None, hs1: HS1 | None = None):
    """Prepare one Fly with raw callbacks and request/completion markers."""
    work = _absolute(work)
    seed = _absolute(seed_iob)
    carrier = _absolute(carrier_pa)
    _validate_modes(voltages_v, None, regional, program is not None)
    if not seed.is_file() or not carrier.is_file():
        raise ValueError("Expected readable single-instance IOB and carrier PA")
    duration_s, max_step_s = flight_interval(duration_s, max_step_s)
    origin_m, scale = _placement(origin_m, scale)
    quality = integer(quality)
    if bool(regions) != regional:
        raise ValueError("Provide regional callbacks separately")
    probes = [[*point, 1] for point in 1000. * _probes(probes_m)]

    _check_release(source)
    module = _module or (_hs1_program(hs1, source) if hs1 is not None else None)
    charge = _number(source.species.charge_c / ELEMENTARY_CHARGE_C)
    mass = _number(source.species.mass_kg / ATOMIC_MASS_KG)
    lines = ["particles {", " coordinates = 0,"]
    for birth, position, velocity in zip(source.time_s, source.position_m, source.velocity_m_s, strict=True):
        pos = ",".join(map(_number, position * 1e3))
        vel = ",".join(map(_number, velocity * 1e-3))
        lines.append(f" standard_beam {{ n=1, tob={_number(birth * 1e6)}, mass={mass}, charge={charge},"
                     f" cwf=1, position=vector({pos}), velocity=vector({vel}) }},")
    lines.append("}")
    adjustable = carrier.suffix == ".pa0"
    if (voltages_v is not None or program is not None) and not adjustable:
        raise ValueError("Map static adjustment to PA0 electrodes")
    evidence = dict(guard=True, native_births=True, origin_m=list(map(float, origin_m)),
                    scale=float(scale), duration_s=float(duration_s))
    working_pa = work / ("carrier"+carrier.suffix)
    domain = dict(pa=working_pa.as_posix(), origin=np.asarray(origin_m)*1e3, scale=scale)
    family = _family(carrier)
    if adjustable:
        meta, groups = _mapping or _electrodes(carrier, family)
        if meta.get("profiles"):
            if voltages_v is None and program is None:
                raise ValueError("Graded arrays require explicit terminal voltages")
            domain["terminals"] = {tag: ref for p in meta["profiles"]
                                   for tag, ref in zip(p[:2], p[7:9], strict=True)}
        if meta.get("mirror_x"):
            domain["mirror_x"] = evidence["mirror_x"] = True
        if "parent" in meta and not windows:
            raise ValueError("Local PA requires verified joint coverage")
        if voltages_v is not None:
            domain["voltages"] = numbered_voltages(groups, voltages_v)
        if program is not None:
            if set(program.fast_adjust_v) != set(groups.values()):
                raise ValueError("Drive table differs from PA IDs")
            domain["voltages"] = dict(program.fast_adjust_v)
            if program.program:
                evidence.update(drive_groups=meta["groups"], inputs=sorted(program.inputs.items()),
                                breaks_s=program.breaks_s)
        internal = _interfaces_mm(meta["owners"])
        if internal:
            if regional or windows or _masks or not domain.get("voltages"):
                raise ValueError("Transparent plates require one explicitly adjusted reference PA")
            domain["through_mm"] = internal
        if meta["owners"] and not regional and not windows:
            labels = carrier.with_suffix(".pa#")
            evidence.update(owners=meta["owners"], labels=labels.as_posix(), stamp=file_stamp(labels))
    sidecar = carrier.with_suffix(".pa-surf")
    if sidecar.exists():
        family += (sidecar,)
    for part in family:
        expected = None
        if dependencies is not None:
            expected = dependencies.get(str(part.resolve()))
            if not expected:
                raise ValueError(f"Missing bound carrier file {part.name}")
        inputs.stage_copy(part, working_pa.with_suffix(part.suffix), expected=expected)
    cfg = dict(domains=[domain],
               particle_count=len(source.particle_id),
               probes=probes, regional=regional, drive_record=drive_record)
    if module is not None:
        _write(work/"collision_hs1.lua", module)
        cfg["hs1"] = evidence["hs1"] = hs1.settings(source)
        evidence.update(gas=hs1.bath.channel.target.kind, model=hs1.bath.channel.model,
                        sample_group=hs1.sample_group)
    values = dict(duration_us=duration_s*1e6, max_step_us=max_step_s*1e6, trajectory_quality=quality)
    if interface_step_s is not None:
        values["interface_step_us"] = _interface_step(interface_step_s, max_step_s, domain.get("through_mm"))*1e6
    if _entries is not None:
        values["ballistic_stop"] = 1
        cfg["contact_us"] = {i: row[0]*1e6 for i, row in enumerate(_entries, 1) if row}
        cfg["rays"] = np.c_[source.time_s*1e6, source.position_m*1e3, source.velocity_m_s*1e-3]
        cfg["qm"] = abs(source.species.charge_c)/source.species.mass_kg
        evidence["ballistic"] = _entries
    if magnetic_field is not None:
        config = _magnet(magnetic_field)
        if "uniform_t" in config:
            values.update(zip(("bx_T", "by_T", "bz_T"), config["uniform_t"], strict=True))
            cfg["uniform_b"] = True
        else:
            cfg["bmap"] = config
            evidence["magnetic_source"] = magnetic_field.name
    bounds = _flight_limits(source, workbench_m, max_steps_per_particle)
    if bounds is not None:
        _fit_pa(bounds, domain)
        cfg["bounds"] = bounds
    if max_steps_per_particle is not None:
        values["max_steps_per_particle"] = max_steps_per_particle
    domain["pa"] = working_pa.name
    evidence["arrays"] = [working_pa.with_suffix(p.suffix).name for p in family]
    if windows:
        install(work, windows, cfg, evidence, inputs, dependencies)
    if _masks:
        values["collision_pa_first"] = len(cfg["domains"])+1
        if not windows:
            domain.update(shape=meta["shape"], pitch=np.multiply(meta["pitch_m"], 1e3))
        install_collisions(work, _masks, cfg, evidence, inputs, dependencies)
    if _entries is not None or (_masks and drive_record):
        physics = windows or (dict(path=carrier, meta=meta),)
        for d, row in zip(cfg["domains"], physics):
            d["references"] = voltage_nodes(row["path"].with_suffix(".pa#"), row["meta"])
    if windows or _masks:
        local_seed = work/"structure.iob"
        inputs.stage_copy(seed, local_seed, expected=dependencies[str(seed)])
        seed = local_seed
    dynamic = program.program if program is not None else ""
    if adjustable:
        describe = program.drives.describe if program else physical_name
        bodies = {i: {} for i in groups.values()}
        for region in [w["meta"] for w in windows] or [meta]:
            for number, instance, local, *_ in region["owners"]:
                bodies[number][physical_name((instance, local))] = None
        labels = [f"PA {i}  field {quote(w['source'])}" for i, w in enumerate(windows, 1)]
        labels.extend(f"PA {i}  contact only" for i, d in enumerate(cfg["domains"], 1) if d.get("occupancy"))
        for key, i in groups.items():
            members = "  ["+", ".join(bodies[i])+"]" if bodies[i] else ""
            labels.append(f"Fast Adjust {i}  {describe(key)}{members}")
        # Emit display text only during staging, outside the flight key.
        text = "\n".join(fill(s, 64, subsequent_indent="    ", break_on_hyphens=False) for s in labels)
        dynamic = f"print({_wire(text)})\n" + dynamic
    program = files(__package__).joinpath("flight.lua").read_text(encoding="ascii")
    helpers = files(__package__).joinpath("voltage_helpers.lua").read_text(encoding="ascii")
    program = program.replace("-- voltage helpers", helpers.strip())
    program = program.replace("-- voltage program", dynamic)
    if regional:
        program = program.replace("-- region settings", stage_regions(work, regions, values, evidence))
    knobs = "\n".join(f"adjustable _{key} = {_number(v)}" for key,v in values.items())
    _write(work/"run.lua", program.replace("-- settings", knobs))
    header = birth_binding(source) + "\n-- msdesign terminal " + json.dumps(evidence, allow_nan=False)
    _write(work / "config.lua", header + "\nreturn " + _wire(cfg) + "\n")
    _write(work / "run.fly2", "\n".join(lines) + "\n")
    _resource(work, "launch.lua")
    return _command(executable, work, "launch.lua", "config.lua") + [seed.as_posix()]


def _check_interfaces(work, meta, cfg):
    """Fast Adjust decodes all responses using PA0's electrode bits. Read only the sheets."""
    owners = meta.get("owners", ())
    planes = _interfaces_mm(owners)
    if not planes and '["through_mm"]' not in cfg:
        return
    if not planes or f'["through_mm"]={_wire(planes)}' not in cfg:
        raise ValueError("Missing or inconsistent transparent interface ownership")
    # A transparent stack has exactly one independent electrode per plane.
    arrays = [f"carrier.pa{i}" for i in range(len(owners)+1)]
    if set(arrays) != set(meta["arrays"]) - {"carrier.pa-surf"}:
        raise ValueError("Incomplete transparent interface response family")
    layout = None
    for name in arrays:
        path = work/name
        with path.open("rb") as stream:
            sym, maximum, nx, ny, nz, flags, pitch = pa_header(stream)
            offset = stream.tell()
        if (sym != 1 or flags & 7 or min(nx, ny, nz) < 3 or not 0 < maximum < np.inf
                or not all(0 < step < np.inf for step in pitch)):
            raise ValueError(f"Invalid interface grid in {name}")
        nodes = np.memmap(path, dtype="<f8", mode="r", offset=offset, shape=(nz, ny, nx))
        if layout is None:
            layout = nx, ny, nz, pitch
            rim = np.ones((ny, nx), dtype=bool)
            rim[1:-1, 1:-1] = False
        elif layout != (nx, ny, nz, pitch):
            raise ValueError(f"Different interface grid in {name}")
        for z in planes.values():
            k = round(z/pitch[2])
            if not 0 < k < nz-1 or abs(k*pitch[2]-z) >= 1e-9:
                raise ValueError(f"Misaligned interface in {name}")
            if not np.isfinite(nodes[k]).all() or not np.array_equal(nodes[k] > maximum, rim):
                raise ValueError(f"Invalid interface electrode flags in {name} at {z} mm")


def export_workbench(work, target):
    """Make an independent, moveable desktop copy from a verified published flight."""
    work, target = _absolute(work), _absolute(target)
    if work in target.parents or (work/"fly_completed").read_bytes() != b"completed\n":
        raise ValueError("Deliver separately from completed original")
    binding, header, cfg = (work/"config.lua").read_text(encoding="ascii").split("\n", 2)
    meta = json.loads(header.removeprefix("-- msdesign terminal "))
    arrays = meta["arrays"]
    if not arrays or sorted(arrays) != sorted(p.name for pat in ("carrier.pa*", "window*.pa*", "collision*.pa") for p in work.glob(pat)):
        raise ValueError("Incomplete or ambiguous workbench PA family")
    names = ["run.fly2", "run.lua", "fly_completed", *arrays]
    if "hs1" in meta:
        names.append("collision_hs1.lua")
    sources = {name: work/name for name in names}
    regions = None
    if "regional_inputs" in meta:
        sources["regional.lua"] = work/"regional.lua"
        layout, _ = (work/"regions.lua").read_text(encoding="ascii").split(",\n", 1)
        regions = layout+"\n"
        for name, (path, stamp) in meta["regional_inputs"].items():
            if file_stamp(Path(path)) != stamp or Path(name).name != name:
                raise ValueError("Regional original changed or invalid name")
            sources[name] = Path(path)
    for path in (*sources.values(), work/"run.iob"):
        file_stamp(path)
    _check_interfaces(work, meta, cfg)
    target.mkdir()
    for name, path in sources.items():
        desktop_copy(path, target/name)
    if regions:
        _write(target/"regions.lua", regions)
    # Keep private provenance (absolute label paths and file identities) in the original only.
    _write(target/"config.lua", binding+"\n"+cfg)
    return desktop_copy(work/"run.iob", target/"run.iob")


def basis_request(inputs: InputFiles, gem, voltages, convergence, *, executable, namespace, executable_identity=None,
                  parent_pa=None):
    executable = _absolute(executable)
    bound = BoundFiles(inputs.identify)
    bound.watch(files(__package__).joinpath("prepare.lua"))
    parent = None
    if (type(gem) is GridProjection and gem.local) != (parent_pa is not None):
        raise ValueError("Local solve requires corresponding parent response")
    if parent_pa is not None:
        path = _absolute(parent_pa)
        family = _family(path)
        dependencies = [bound.identify(p) for p in (path.with_suffix(".json"), *family)]
        meta, groups = _electrodes(path, family)
        if (meta.get("problem") != gem.problem or groups != gem.groups
                or np.any(np.asarray(gem.pitch_m) > meta["pitch_m"])):
            raise ValueError("Parent response differs in geometry, excitation or scale")
        surface, maximum, _ = grid_header(path, meta, bound.watch)
        if surface:
            dependencies.append(bound.identify(surface))
        offset = np.subtract(gem.origin_m, meta["origin_m"])
        end = offset + np.multiply(np.subtract(gem.nodes.shape, 1), gem.pitch_m)
        span = np.multiply(np.subtract(meta["shape"], 1), meta["pitch_m"])
        if np.any(offset < 0) or np.any(end > span+8*np.spacing(span)):
            raise ValueError("Local solve exceeds parent response")
        if "parent" in meta and (np.any(offset <= 0) or np.any(end >= span-8*np.spacing(span))):
            raise ValueError("Nested domain must lie strictly inside parent transfer boundary")
        # Native electrode marking adds twice the header scale to a double.
        parent = dict(path=path.as_posix(), offset_mm=offset*1e3, roundoff_v=16*np.spacing(2*maximum))
    if executable_identity is not None and bound.identify(executable) != executable_identity:
        raise ValueError("Field program changed")
    if isinstance(gem, GemProjection):
        gem.require_field_support(watch=bound.watch)
    elif isinstance(gem, tuple):
        gem = gem[0], dict(gem[1])
    voltages = dict(voltages)

    def materialize(work):
        bound.check()
        return prepare_command(executable, work, gem, electrode_voltages=voltages, convergence=convergence,
                               parent=parent)
    key = preparation_key(executable, gem, voltages, convergence, identify=bound.identify)
    if parent:
        key = _digest((key, TRANSFER, parent, dependencies))
    text = gem[0] if isinstance(gem, tuple) else gem.gem
    dimensions = text.split("pa_define(", 1)[1].split(",", 3)[:3]
    size = (2 + len(voltages)) * (56 + 8*prod(map(int, dimensions))) + len(text)
    names = ("process.log", "geometry.gem", "field.json", "field.pa#", *(f"field.pa{i}" for i in range(len(voltages)+1)))

    def collect(work):
        products = pa_files(work, "field", names)
        if isinstance(gem, (GridProjection, GemProjection)) and gem.surface == "fractional":
            # Aligned surfaces can legitimately produce no sidecar. Retain the actual fact.
            path = work/"field.json"
            meta = json.loads(path.read_text(encoding="ascii"))
            side = work/"field.pa-surf"
            meta["surface_bytes"] = side.stat().st_size if side.exists() else 0
            path.write_text(json.dumps(meta, allow_nan=False), encoding="ascii")
        return products

    return Operation(method="simion.refine.v2", kind="prepare", key=f"{namespace}/{key}",
                     prepare=materialize, observe=partial(observe, action="refine"),
                     collect=collect, peak_bytes=size,
                     exclusive=EXCLUSIVE_PROCESSES, check_inputs=bound.check), "field.pa0"


def flight_request(inputs: InputFiles, source, *, executable, namespace, regions=(), dependencies=None, magnetic_field=None,
                   executable_identity=None, program_ids=None, drives=None, drive_record=False, _fixed=None,
                   coverage=None, arrays=None, accuracy=None, collision_pas=(), ballistic_geometry=None, **options):
    """Freeze mutable wire values once for both the key and the command."""
    _validate_modes(options.get("voltages_v"), options.get("rf"), options.get("regional", False), drives is not None)
    _check_release(source)
    if _fixed is not None:
        _fixed.check()
    bound = BoundFiles(_fixed.identify if _fixed is not None else inputs.identify)
    if {"windows", "_masks", "_entries"} & options.keys():
        raise ValueError("Derive PA windows from joint coverage")
    if any(v is not None for v in (coverage, arrays, accuracy)):
        if (any(v is None for v in (coverage, arrays, accuracy, drives))
                or {"origin_m", "carrier_pa", "scale"} & options.keys() or regions):
            raise ValueError("Bind joint coverage, accuracy, PA files and common drives using actual grid poses")
        rows = native_windows(coverage, arrays, accuracy, watch=bound.watch)
        options.update(windows=rows, carrier_pa=rows[0]["path"], origin_m=coverage.windows[0].computed.low_m)
        if "workbench_m" not in options:
            options["workbench_m"] = coverage.domain.low_m, coverage.domain.high_m
        elif not np.array_equal(options["workbench_m"], (coverage.domain.low_m, coverage.domain.high_m)):
            raise ValueError("Multi-PA workbench requires complete field coverage")
    if boolean(drive_record) and drives is None:
        raise ValueError("Voltage readback requires named dynamic drives")
    if {"program", "_mapping", "_module"} & options.keys():
        raise ValueError("Build workbench program from named scientific drives")
    executable = _absolute(executable)
    regions, options = deepcopy((regions, options))
    if magnetic_field is not None:
        options["magnetic_field"] = magnetic_field
    for path in ("seed_iob", "carrier_pa"):
        options[path] = _absolute(options[path])
    if bool(regions) != options.get("regional", False):
        raise ValueError("Provide regional callbacks separately")
    options["duration_s"], options["max_step_s"] = flight_interval(options["duration_s"], options["max_step_s"])
    _placement(options.get("origin_m", (0., 0., 0.)), options.get("scale", 1.))
    integer(options.get("quality", 8))
    _probes(options.get("probes_m", ()))
    _flight_limits(source, options.get("workbench_m"), options.get("max_steps_per_particle"))
    carrier = Path(options["carrier_pa"])
    binary = bound.identify(executable)
    family = _family(carrier)
    current = native_inputs(options["seed_iob"], carrier, regions=regions,
                            identify=bound.identify, watch=bound.watch)
    extra = {}
    for i, row in enumerate(options.get("windows", ()), 1):
        path = row["path"]
        row["files"] = _family(path)
        if i > 1:
            current.update(native_inputs(options["seed_iob"], path, identify=bound.identify, watch=bound.watch))
            row["copies"] = row["files"] + ((row["surface"],) if row["surface"] else ())
            extra.update({f"window{i}"+p.suffix: p for p in row["copies"]})
    regional = options.get("regional", False)
    scripts = programs(regional, watch=bound.watch)
    hs1 = options.get("hs1")
    if hs1 is not None:
        bound.watch(hs1.program)
    module = _hs1_program(hs1, source) if hs1 is not None else None
    if (dependencies is not None and current != dependencies
            or executable_identity is not None and executable_identity != binary
            or program_ids is not None and program_ids != scripts):
        raise ValueError("Field file, workbench or program changed")
    windows = options.get("windows", ())
    mapping = None
    if carrier.suffix == ".pa0":
        mapping = _electrodes(carrier, family, windows[0]["meta"] if windows else None)
    collision_pas = tuple(collision_pas)
    if mapping and mapping[0].get("mirror_x") and (collision_pas or regional or windows):
        raise ValueError("X reflection requires a single field and contact PA")
    if collision_pas:
        if not mapping or regional or options.get("scale", 1.) != 1.:
            raise ValueError("Separate contact requires original-scale physical PA0 and joint geometry")
        if windows:
            base = next(row["meta"] for row in windows if "parent" not in row["meta"])
            origin = coverage.domain.low_m
        else:
            base, origin = mapping[0], options.get("origin_m", (0.,)*3)
            grid_header(carrier, base, bound.watch)
        masks = collision_windows(collision_pas, base, origin, bound, current)
        options["_masks"] = masks
        extra.update({f"collision{i}.pa": Path(m["labels"]) for i, m in enumerate(masks, 1)})
    if windows or collision_pas:
        _check_seed(options["seed_iob"], (len(windows) or 1) + len(collision_pas))
    if mapping and "parent" in mapping[0] and not windows:
        raise ValueError("Local PA requires verified joint coverage")
    for row in windows[1:]:
        if _electrodes(row["path"], row["files"], row["meta"])[1] != mapping[1]:
            raise ValueError("Inconsistent response family")
    if options.get("voltages_v") is not None:
        if not mapping:
            raise ValueError("Map static adjustment to PA0 electrodes")
        numbered_voltages(mapping[1], options["voltages_v"])
    if drives is not None:
        if not mapping:
            raise ValueError("Named drives require adjustable PA0")
        _, groups = mapping
        first = float(min(source.time_s))
        window = first, float(max(source.time_s))+options["duration_s"]
        plan = voltage_settings(drives, groups, display_s=first, window_s=window, record=drive_record,
                                separate=bool(collision_pas))
        if plan.program and len(options.get("probes_m", ())):
            raise ValueError("Static probes cannot verify dynamic fields")
        if drive_record and not plan.program:
            raise ValueError("Use static probes for DC")
        options.update(program=plan, drive_record=drive_record)
    if ballistic_geometry is not None:
        if (drives is None or plan.program or any(plan.fast_adjust_v.values()) or magnetic_field is not None
                or hs1 is not None or regional or windows or options.get("scale", 1.) != 1.
                or options.get("workbench_m") is None):
            raise ValueError("Ballistic control requires zero DC, no magnetic field or gas and unscaled full-domain PA")
        domain = Extent(*options["workbench_m"])
        if (grid_problem(ballistic_geometry, domain, ideal_grids=()) != mapping[0].get("problem")
                or not np.array_equal(options.get("origin_m", (0.,)*3), domain.low_m)):
            raise ValueError("Ballistic geometry or coordinates differ from field problem")
        options["_entries"] = ballistic_entries(source, ballistic_geometry, options["duration_s"])
    if mapping and not windows and not collision_pas and (
            ballistic_geometry is not None or mapping[0].get("surface") == "fractional" or mapping[0].get("mirror_x")):
        grid_header(carrier, mapping[0], bound.watch)
    key = flight_key(executable, source=source, regions=regions, dependencies=current,
                     identify=bound.identify, executable_identity=binary, program_ids=scripts, _module=module, **options)

    def check_inputs():
        bound.check()
        if _family(carrier) != family or any(_family(r["path"]) != r["files"] for r in windows[1:]):
            raise ValueError("Native response files changed")

    sidecar = carrier.with_suffix(".pa-surf")
    parts = family + ((sidecar,) if sidecar.exists() else ())
    copied = tuple("carrier"+p.suffix for p in parts)
    copied += tuple(extra)
    copies = sum(bound.watch(p)[2] for p in (*parts, *extra.values()))
    copies += sum(Path(r["path"]).stat().st_size for r in regions if "volts" in r)
    step = options["max_step_s"]
    if options.get("interface_step_s") is not None:
        transparent = mapping and _interfaces_mm(mapping[0]["owners"])
        step = _interface_step(options["interface_step_s"], step, transparent)
    steps = options.get("max_steps_per_particle") or ceil(options["duration_s"]/step)
    samples = len(source.particle_id) * (2 + steps)
    peak = copies + 256*(samples + len(options.get("probes_m", ())))

    if options.get("hs1") is not None:
        peak += 65536 + 256*samples
    if drive_record:
        peak += int(samples)*(len(groups)+10)*32*10

    def materialize(work):
        check_inputs()
        return flight_command(executable, work, inputs=inputs, source=source, regions=regions,
                              dependencies=current, _mapping=mapping, _module=module, **options)

    def collect(work):
        names = ("process.log", "fly_started", "fly_completed", "trajectory.jsonl", "terminal.json", "field_samples.json",
                 "config.lua", "run.iob", "run.fly2", "run.lua")
        # A regional response is saved only when a particle actually enters its window.
        adjusted = tuple(f"region{i}.pa0" for i, r in enumerate(regions, 1)
                         if "volts" in r and (work/f"region{i}.pa0").is_file())
        if options.get("hs1") is not None:
            names += ("collision_hs1.lua",)
        if drive_record:
            names += ("drive.jsonl",)
        if regions:
            names += ("regions.lua", "regional.lua")
        return Files(names + copied + adjusted, copied + adjusted)

    return Operation(method="simion.driven.v4" if drives is not None else "simion.fly.v4", kind="fly", key=f"{namespace}/{key}",
                     prepare=materialize, observe=partial(observe, action="fly"), collect=collect,
                     peak_bytes=peak, exclusive=EXCLUSIVE_PROCESSES, check_inputs=check_inputs)
