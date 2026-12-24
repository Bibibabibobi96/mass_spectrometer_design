"""SIMION field and flight identities, commands and workspace files."""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from functools import partial
from hashlib import sha256
from importlib.resources import files
from math import ceil
from pathlib import Path
from textwrap import fill
from types import MappingProxyType
from urllib.parse import quote

import numpy as np

from ...fields.electric import UniformField
from ...fields.response import GridDomain
from ...geometry.electrodes import physical_name
from ...geometry.extent import Extent
from ...invocations.operation import Files, Growth, InputFiles, Operation, Submission
from ...particles.release import ParticleRelease
from ...physics.quantities import array64, boolean, channel_key, integer, real64, vector
from ...tracing.contacts import ballistic_entries
from ..desktop import BoundFiles, EXCLUSIVE_PROCESSES, desktop_copy, file_stamp
from .evidence import observe, pa_files
from .geometry import GemProjection, numbered_voltages
from .grid import GridProjection, array_growth, array_spec, grid_problem, owners, profiles
from .gas import HS1
from .regional import region_paths, stage_regions
from .terminal import voltage_nodes
from .windows import TRANSFER, collision_windows, grid_header, install, install_collisions, native_windows
from .voltages import VoltageSettings, scalable_inputs, voltage_settings
from .inputs import (_BATCH_ARGS, _GEOMETRY_ONLY_PREFIX, _absolute, _number, _resource,
                     _wire, _write, birth_binding, pa_header, write_births)


def _command(executable, work, program, config, cores=1):
    return [str(_absolute(executable)), *_BATCH_ARGS, f"--num-threads={cores}", "lua",
            (work / program).as_posix(), (work / config).as_posix()]


def _family(carrier):
    """Files needed by the native Fast Adjust panel. PA# is only read on contact."""
    if carrier.suffix == ".pa":
        return (carrier,)
    if carrier.suffix != ".pa0":
        raise ValueError("Fly requires plain PA or fully mapped PA0")
    return tuple(sorted(carrier.parent.glob(carrier.stem+".pa[0-9+]*")))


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
    return _dependencies(seed_iob, carrier, _family(carrier), regions, identify, watch)


def _dependencies(seed_iob, carrier, family, regions, identify, watch):
    paths = {Path(seed_iob), carrier, *family}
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


def programs(regional=False, *, identify):
    names = ("flight.lua", "voltage_helpers.lua", "launch.lua") + (("regional.lua",) if regional else ())
    return {name: identify(files(__package__).joinpath(name)) for name in names}


def sweep_inputs(inputs: InputFiles, seed_iob, field, *, executable, executable_identity):
    """Bind the fixed inputs once for a scan on one published response."""
    bound = BoundFiles(inputs.identify)
    if bound.identify(executable) != executable_identity:
        raise ValueError("Scan program changed")
    return dict(seed_iob=seed_iob, carrier_pa=field, executable=executable, executable_identity=executable_identity,
                dependencies=native_inputs(seed_iob, field, identify=bound.identify, watch=bound.watch),
                program_ids=programs(identify=bound.identify), _fixed=bound)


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


def preparation_key(executable, gem_text, voltages, convergence, *, identify, cores=1):
    prepared = _basis_inputs(gem_text, voltages, convergence)
    return _basis_key(executable, gem_text, prepared, identify, cores)


def _basis_key(executable, gem_text, prepared, identify, cores):
    problem = ((gem_text.problem, gem_text.origin_m, gem_text.local)
               if isinstance(gem_text, (GridProjection, GemProjection)) else None)
    gem_text, keys, voltages, convergence = prepared
    binary = _absolute(executable)
    return _digest((str(binary), identify(binary), gem_text, problem, keys, voltages, convergence, cores,
                    files(__package__).joinpath("prepare.lua").read_text(encoding="ascii")))


def _hs1_program(hs1, source):
    if type(hs1) is not HS1:
        raise ValueError("Specify official HS1 program and gas settings")
    return hs1.bind(source)


def _flight_key(binary, identity, dependencies, source, scripts, regions, module, **conditions):
    seed, carrier = conditions.pop("seed_iob"), conditions.pop("carrier_pa")
    conditions["regions"] = regions
    if module is not None:
        conditions["hs1_program"] = _digest(module)
    return _digest((binary, identity, seed, carrier, dependencies, source.birth_digest, conditions, scripts))


def _basis_inputs(projection, voltages, convergence, *, watch=file_stamp):
    if isinstance(projection, str):
        if projection.startswith(_GEOMETRY_ONLY_PREFIX):
            raise ValueError(projection.splitlines()[0])
        raise ValueError("Preserve GEM group mapping")
    if isinstance(projection, tuple):
        gem, groups = projection
    else:
        if isinstance(projection, GemProjection):
            projection.require_field_support(watch=watch)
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
    if voltages is not None and (not isinstance(voltages, Mapping) or not voltages):
        raise ValueError("Static adjustment requires all named voltages")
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
    prepared = _basis_inputs(gem_text, electrode_voltages, convergence)
    return _stage_basis(executable, work, gem_text, prepared, parent)


def _stage_basis(executable, work, projection, prepared, parent, cores=1, combined=None):
    grid = projection if isinstance(projection, (GridProjection, GemProjection)) and projection.problem else None
    gem_text, keys, electrode_voltages, convergence = prepared
    cfg = dict(gem=(work / "geometry.gem").as_posix(), raw=(work / "field.pa#").as_posix(),
               out=(work / "field.pa0").as_posix(), voltages=electrode_voltages,
               convergence=convergence)
    _write(work / "geometry.gem", gem_text)
    metadata = dict(groups=keys, owners=owners(gem_text))
    if combined:
        rows, cfg["voltages"] = combined
        metadata["directions"] = rows
        _write(work/"field.pa+", "potential_array { scalable_electrodes = "+
               _wire([values for _, values in rows])+" }\n")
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
    return _command(executable, work, "prepare.lua", "prepare_config.lua", cores)


def _electrodes(carrier, family, meta=None):
    if meta is None:
        meta = json.loads(carrier.with_suffix(".json").read_text(encoding="ascii"))
    groups = {channel_key(tuple(key)): i for i, key in enumerate(meta["groups"], 1)}
    size = len(meta.get("directions", groups))
    required = {carrier.with_suffix(f".pa{i}") for i in range(size+1)}
    if "directions" in meta:
        required.add(carrier.with_suffix(".pa+"))
    if not groups or len(groups) != len(meta["groups"]) or set(family) != required:
        raise ValueError("Native responses do not match electrode IDs")
    return meta, groups


def _interfaces_mm(owners):
    return {row[0]: row[4][2]*1e3 for row in owners if row[3] == "transparent"}


def _interface_step(limit, maximum, transparent):
    limit = real64(limit)
    if not transparent or not 0 < limit <= maximum:
        raise ValueError("Interface step requires transparent plates and a positive limit within max_step_s")
    return limit


def _stage_flight(executable, work, *, inputs, seed_iob, carrier_pa, source, duration_s,
                  mapping, module, magnetic_name, parts, internal, dependencies, bounds, origin_m, scale,
                  max_step_s, probes_m, quality, magnetic_field=None, windows=(), _masks=(), _entries=None,
                  voltages_v=None, program=None, drive_record=False, regional=False, regions=(),
                  interface_step_s=None, max_steps_per_particle=None, hs1=None, combined_panel=None):
    """Translate a bound request into workbench files without interpreting the inputs again."""
    work = _absolute(work)
    seed, carrier = seed_iob, carrier_pa
    probes = [[*point, 1] for point in 1000. * probes_m]
    adjustable = mapping is not None
    evidence = dict(guard=True, native_births=True, origin_m=list(map(float, origin_m)),
                    scale=float(scale), duration_s=float(duration_s))
    working_pa = work / ("carrier"+carrier.suffix)
    domain = dict(pa=working_pa.as_posix(), origin=np.asarray(origin_m)*1e3, scale=scale)
    if adjustable:
        meta, _ = mapping
        if meta.get("profiles"):
            domain["terminals"] = {tag: ref for p in meta["profiles"]
                                   for tag, ref in zip(p[:2], p[7:9], strict=True)}
        if meta.get("mirror_x"):
            domain["mirror_x"] = evidence["mirror_x"] = True
        if voltages_v is not None:
            domain["voltages"] = voltages_v
        if program is not None:
            domain["voltages"] = dict(program.fast_adjust_v)
            if combined_panel is not None:
                domain["physical"] = domain["voltages"]
                domain["references"] = voltage_nodes(carrier.with_suffix(".pa#"), meta)
                domain["voltages"] = combined_panel
            if program.program:
                evidence.update(drive_groups=meta["groups"], inputs=sorted(program.inputs.items()),
                                breaks_s=program.breaks_s)
        if internal:
            domain["through_mm"] = internal
        if meta["owners"] and not regional and not windows:
            labels = carrier.with_suffix(".pa#")
            evidence.update(owners=meta["owners"], labels=labels.as_posix(), stamp=file_stamp(labels))
    for part in parts:
        inputs.stage_copy(part, working_pa.with_suffix(part.suffix), expected=dependencies[str(part.resolve())])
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
        values["interface_step_us"] = interface_step_s*1e6
    if _entries is not None:
        values["ballistic_stop"] = 1
        cfg["contact_us"] = {i: row[0]*1e6 for i, row in enumerate(_entries, 1) if row}
        cfg["rays"] = np.c_[source.time_s*1e6, source.position_m*1e3, source.velocity_m_s*1e-3]
        cfg["qm"] = abs(source.species.charge_c)/source.species.mass_kg
        evidence["ballistic"] = _entries
    if magnetic_field is not None:
        if "uniform_t" in magnetic_field:
            values.update(zip(("bx_T", "by_T", "bz_T"), magnetic_field["uniform_t"], strict=True))
            cfg["uniform_b"] = True
        else:
            cfg["bmap"] = magnetic_field
            evidence["magnetic_source"] = magnetic_name
    if bounds is not None:
        _fit_pa(bounds, domain)
        cfg["bounds"] = bounds
    if max_steps_per_particle is not None:
        values["max_steps_per_particle"] = max_steps_per_particle
    domain["pa"] = working_pa.name
    evidence["arrays"] = [working_pa.with_suffix(p.suffix).name for p in parts]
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
    _write_program(work, program, mapping, windows, regions, cfg, values, evidence)
    header = birth_binding(source) + "\n-- msdesign terminal " + json.dumps(evidence, allow_nan=False)
    _write(work / "config.lua", header + "\nreturn " + _wire(cfg) + "\n")
    write_births(work / "run.fly2", source)
    _resource(work, "launch.lua")
    return _command(executable, work, "launch.lua", "config.lua") + [seed.as_posix()]


def _write_program(work, program, mapping, windows, regions, cfg, values, evidence):
    dynamic = program.program if program is not None else ""
    if mapping is not None:
        meta, groups = mapping
        describe = program.drives.describe if program else physical_name
        bodies = {i: {} for i in groups.values()}
        for region in [w["meta"] for w in windows] or [meta]:
            for number, instance, local, *_ in region["owners"]:
                bodies[number][physical_name((instance, local))] = None
        labels = [f"PA {i}  field {quote(w['source'])}" for i, w in enumerate(windows, 1)]
        labels.extend(f"PA {i}  contact only" for i, d in enumerate(cfg["domains"], 1) if d.get("occupancy"))
        for i, (supply, column) in enumerate(meta.get("directions", ()), 1):
            name = physical_name(tuple(supply)) if supply else "Fixed offset"
            labels.append(f"Fast Adjust {i}  {name} x {max(map(abs, column)):g}")
        for key, i in groups.items():
            members = "  ["+", ".join(bodies[i])+"]" if bodies[i] else ""
            title = "Electrode" if "directions" in meta else "Fast Adjust"
            labels.append(f"{title} {i}  {describe(key)}{members}")
        # Emit display text only during staging, outside the flight key.
        text = "\n".join(fill(s, 64, subsequent_indent="    ", break_on_hyphens=False) for s in labels)
        dynamic = f"print({_wire(text)})\n" + dynamic
    program = files(__package__).joinpath("flight.lua").read_text(encoding="ascii")
    helpers = files(__package__).joinpath("voltage_helpers.lua").read_text(encoding="ascii")
    program = program.replace("-- voltage helpers", helpers.strip())
    program = program.replace("-- voltage program", dynamic)
    if regions:
        program = program.replace("-- region settings", stage_regions(work, regions, values, evidence))
    knobs = "\n".join(f"adjustable _{key} = {_number(v)}" for key,v in values.items())
    _write(work/"run.lua", program.replace("-- settings", knobs))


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


def prepare_basis(scope: Submission, projection, voltages, *, convergence, **settings):
    """Prepare the native field response and return its actual carrier."""
    if type(scope) is not Submission or scope.kind != "prepare":
        raise ValueError("Expected a preparation submission")
    if scope.cores is not None:
        settings.setdefault("cores", scope.cores)
    op, name = basis_request(scope.inputs, projection, voltages, convergence, **settings)
    return scope.send(op) / name


def fly(scope: Submission, source, **settings):
    """Run or reuse one motion record. Passive observations are independent."""
    if type(scope) is not Submission or scope.kind != "fly":
        raise ValueError("Expected a flight submission")
    return scope.send(flight_request(scope.inputs, source, **settings))


def basis_request(inputs: InputFiles, gem, voltages, convergence, *, executable, namespace, executable_identity=None,
                  parent_pa=None, cores=1, input_drives=None):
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
        if "directions" in meta:
            raise ValueError("Local transfer requires individual electrode responses")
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
    combined = None
    if input_drives is not None:
        if voltages is not None or parent or not getattr(gem, "problem", None):
            raise ValueError("Use one installed PA and a single source of supply values")
        voltages = input_drives.voltages_v(0.)
    prepared = _basis_inputs(gem, voltages, convergence, watch=bound.watch)
    text, keys, voltages, _ = prepared
    if input_drives is not None:
        if profiles(text) or _interfaces_mm(owners(text)):
            raise ValueError("Use individual responses for graded or transparent electrodes")
        combined = scalable_inputs(input_drives, keys)

    def materialize(work):
        bound.check()
        return _stage_basis(executable, _absolute(work), gem, prepared, parent, cores, combined)

    key = _basis_key(executable, gem, prepared, bound.identify, cores)
    if combined:
        key = _digest((key, combined))
        voltages = combined[1]
    if parent:
        key = _digest((key, TRANSFER, parent, dependencies))
    dimensions = text.split("pa_define(", 1)[1].split(",", 3)[:3]
    growth = array_growth(dimensions, 2 + len(voltages), text, getattr(gem, "surface", None) == "fractional")
    names = ("process.log", "geometry.gem", "field.json", "field.pa#", *(f"field.pa{i}" for i in range(len(voltages)+1)))
    if combined:
        names += ("field.pa+",)

    def collect(work):
        products = pa_files(work, "field", names)
        if isinstance(gem, (GridProjection, GemProjection)) and gem.surface == "fractional":
            # Aligned surfaces can legitimately produce no sidecar. Retain the actual fact.
            path = work/"field.json"
            meta = json.loads(path.read_text(encoding="ascii"))
            side = work/"field.pa-surf"
            meta["surface_bytes"] = side.stat().st_size if side.exists() else 0
            path.write_text(json.dumps(meta, allow_nan=False), encoding="ascii")
        shared = tuple(n for n in products.products if n in (
            "field.json", "geometry.gem", "field.pa#", "field.pa-surf", "field.pa+"))
        directions = [k for k, _ in combined[0]] if combined else keys
        outputs = [("response", physical_name(k) if k else "offset", (*shared, f"field.pa{i}"))
                   for i, k in enumerate(directions, 1)]
        outputs.append(("field", None, (*shared, "field.pa0")))
        return Files(products.products, outputs=outputs)

    return Operation(method="simion.refine.v2", kind="prepare", key=f"{namespace}/{key}",
                     prepare=materialize, observe=partial(observe, action="refine"),
                     collect=collect, growth=growth, scale=_digest((bound.identify(executable), text, len(voltages))), cores=cores,
                     exclusive=EXCLUSIVE_PROCESSES, check_inputs=bound.check, inputs=bound.identities), "field.pa0"


def _bind_arrays(options, bound, regions, coverage, collision_pas, dependencies):
    """Resolve the physical response family, additional windows and collision-only arrays together."""
    carrier = Path(options["carrier_pa"])
    family = _family(carrier)
    current = _dependencies(options["seed_iob"], carrier, family, regions, bound.identify, bound.watch)
    extra = {}
    for i, row in enumerate(options.get("windows", ()), 1):
        path = row["path"]
        row["files"] = family if i == 1 else _family(path)
        if i > 1:
            current.update(_dependencies(options["seed_iob"], path, row["files"], (), bound.identify, bound.watch))
            row["copies"] = row["files"] + ((row["surface"],) if row["surface"] else ())
            extra.update({f"window{i}"+p.suffix: p for p in row["copies"]})
    regional = options.get("regional", False)
    if dependencies is not None and current != dependencies:
        raise ValueError("Native field files changed")
    windows = options.get("windows", ())
    mapping = None
    if carrier.suffix == ".pa0":
        mapping = _electrodes(carrier, family, windows[0]["meta"] if windows else None)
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
        if "directions" in row["meta"] or _electrodes(row["path"], row["files"], row["meta"])[1] != mapping[1]:
            raise ValueError("Inconsistent response family")
    return family, current, extra, mapping


def flight_request(inputs: InputFiles, source, *, executable, namespace, regions=(), dependencies=None, magnetic_field=None,
                   executable_identity=None, program_ids=None, drives=None, drive_record=False, _fixed=None,
                   coverage=None, arrays=None, accuracy=None, collision_pas=(), ballistic_geometry=None, **options):
    """Freeze mutable wire values once for both the key and the command."""
    _validate_modes(options.get("voltages_v"), options.get("rf"), options.get("regional", False), drives is not None)
    _check_release(source)
    if "planes" in options:
        raise ValueError("Offline planes belong to extraction only")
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
    unknown = options.keys() - {"seed_iob", "carrier_pa", "duration_s", "max_step_s", "windows",
                                "voltages_v", "origin_m", "scale", "probes_m", "regional", "quality",
                                "interface_step_s", "workbench_m", "max_steps_per_particle", "hs1"}
    if unknown:
        raise TypeError(f"Unknown flight inputs: {sorted(unknown)}")
    executable = _absolute(executable)
    regions, options = deepcopy((regions, options))
    if magnetic_field is not None:
        options["magnetic_field"] = _magnet(magnetic_field)
    for path in ("seed_iob", "carrier_pa"):
        options[path] = _absolute(options[path])
    if bool(regions) != options.get("regional", False):
        raise ValueError("Provide regional callbacks separately")
    options["duration_s"], options["max_step_s"] = flight_interval(options["duration_s"], options["max_step_s"])
    origin_m, scale = _placement(options.get("origin_m", (0., 0., 0.)), options.get("scale", 1.))
    quality = integer(options.get("quality", 8))
    probes = _probes(options.get("probes_m", ()))
    bounds = _flight_limits(source, options.get("workbench_m"), options.get("max_steps_per_particle"))
    binary = bound.identify(executable)
    regional = options.get("regional", False)
    collision_pas = tuple(collision_pas)
    family, current, extra, mapping = _bind_arrays(options, bound, regions, coverage, collision_pas, dependencies)
    carrier, windows = options["carrier_pa"], options.get("windows", ())
    scripts = programs(regional, identify=bound.identify)
    hs1 = options.get("hs1")
    if hs1 is not None:
        bound.watch(hs1.program)
    module = _hs1_program(hs1, source) if hs1 is not None else None
    if (executable_identity is not None and executable_identity != binary
            or program_ids is not None and program_ids != scripts):
        raise ValueError("Field file, workbench or program changed")
    voltages = None
    if mapping and "directions" in mapping[0]:
        rows, options["combined_panel"] = scalable_inputs(drives, tuple(mapping[1]))
        if windows or regional or collision_pas or rows != mapping[0]["directions"]:
            raise ValueError("Combined PA needs the original fixed wiring on a single PA")
    if options.get("voltages_v") is not None:
        if not mapping:
            raise ValueError("Map static adjustment to PA0 electrodes")
        voltages = numbered_voltages(mapping[1], options["voltages_v"])
        options["voltages_v"] = sorted((k, voltages[i]) for k, i in mapping[1].items())
    if drives is not None:
        if not mapping:
            raise ValueError("Named drives require adjustable PA0")
        _, groups = mapping
        first = float(source.time_s.min())
        window = first, float(source.time_s.max())+options["duration_s"]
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
    internal = _interfaces_mm(mapping[0]["owners"]) if mapping else {}
    if internal and (regional or windows or collision_pas or (voltages is None and drives is None)):
        raise ValueError("Transparent plates require one explicitly adjusted reference PA")
    if mapping and mapping[0].get("profiles") and voltages is None and drives is None:
        raise ValueError("Graded arrays require explicit terminal voltages")
    key = _flight_key(executable, binary, current, source, scripts, regions, module, **options)

    def check_inputs():
        bound.check()
        if _family(carrier) != family or any(_family(r["path"]) != r["files"] for r in windows[1:]):
            raise ValueError("Native response files changed")

    sidecar = carrier.with_suffix(".pa-surf")
    parts = family + ((sidecar,) if sidecar.exists() else ())
    copied = tuple("carrier"+p.suffix for p in parts)
    copied += tuple(extra)
    copies = sum(bound.watch(p)[2] for p in (*parts, *extra.values()))
    regional_bytes = sum(Path(r["path"]).stat().st_size for r in regions if "volts" in r)
    step = options["max_step_s"]
    if options.get("interface_step_s") is not None:
        step = options["interface_step_s"] = _interface_step(options["interface_step_s"], step, internal)
    # Smaller native steps, contact and repeated force callbacks can all increase output.
    steps = int(options.get("max_steps_per_particle") or ceil(options["duration_s"]/step))
    count = len(source.particle_id)
    samples = count * (2 + steps)
    growth = [Growth("Working copies", copies, retained=0),
              Growth("Workbench, births and probes", (128 << 10)+512*(count+len(probes)), "estimated"),
              Growth("Trajectory JSONL", 256*samples, "estimated")]
    if windows or collision_pas:
        growth.append(Growth("IOB template", bound.watch(options["seed_iob"])[2], retained=0))
    if regional_bytes:
        growth.append(Growth("Reachable regional PA0", regional_bytes, "estimated", retained=0))
    if hs1 is not None:
        growth.append(Growth("Collision records", 65536 + 256*samples, "estimated"))
    if drive_record:
        growth.append(Growth("Drive JSONL", samples*(len(groups)+10)*32*10, "estimated"))
    if magnetic_field is not None and "local_t" in options["magnetic_field"]:
        values = options["magnetic_field"]["local_t"]
        growth.append(Growth("Lua magnetic map", 32*int(values.size), "estimated"))
    cost_key = _digest((binary, scripts, count, steps, step, options["duration_s"], quality, copies,
                     len(probes), regional_bytes, len(windows), len(collision_pas), drive_record,
                     len(groups) if drive_record else 0, options.get("interface_step_s"), module,
                     options.get("max_steps_per_particle"), source.species, options.get("program"),
                     hs1.settings(source) if hs1 else None, magnetic_field is not None))

    options.pop("workbench_m", None)
    options.update(origin_m=origin_m, scale=scale, quality=quality, bounds=bounds, probes_m=probes,
                   voltages_v=voltages, internal=internal, parts=parts, mapping=mapping, module=module,
                   magnetic_name=getattr(magnetic_field, "name", None))

    def materialize(work):
        check_inputs()
        return _stage_flight(executable, work, inputs=inputs, source=source, regions=regions,
                             dependencies=current, **options)

    def collect(work):
        names = ("process.log", "fly_started", "fly_completed", "trajectory.jsonl", "terminal.json", "field_samples.json",
                 "config.lua", "run.iob", "run.fly2", "run.lua")
        # A regional response is saved only when a particle actually enters its window.
        adjusted = tuple(f"region{i}.pa0" for i, r in enumerate(regions, 1)
                         if "volts" in r and (work/f"region{i}.pa0").is_file())
        if hs1 is not None:
            names += ("collision_hs1.lua",)
        if drive_record:
            names += ("drive.jsonl",)
        if regions:
            names += ("regions.lua", "regional.lua")
        births = ("config.lua", "run.fly2")
        proof = (*births, "fly_started", "fly_completed", "terminal.json")
        outputs = (("births", None, births),
                   ("motion", None, (*proof, "trajectory.jsonl")),
                   ("terminals", None, proof),
                   ("samples", None, ("config.lua", "field_samples.json")))
        if drive_record:
            outputs += (("drive", None, ("config.lua", "drive.jsonl")),)
        return Files(names + copied + adjusted, copied + adjusted, outputs)

    return Operation(method="simion.driven.v4" if drives is not None else "simion.fly.v4", kind="fly", key=f"{namespace}/{key}",
                     prepare=materialize, observe=partial(observe, action="fly"), collect=collect,
                     growth=tuple(growth), scale=cost_key, exclusive=EXCLUSIVE_PROCESSES,
                     check_inputs=check_inputs, inputs=bound.identities)
