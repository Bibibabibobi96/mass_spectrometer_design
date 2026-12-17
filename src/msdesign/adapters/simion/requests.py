"""SIMION 场准备与飞行的输入身份、命令和工作文件。"""

import json
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from importlib.resources import files
from math import ceil, pi, prod
from pathlib import Path
from shutil import copyfile

import numpy as np

from ...fields.drive import RFDrive
from ...physics.quantities import real64
from ...physics.species import ATOMIC_MASS_KG, ELEMENTARY_CHARGE_C
from ...store.assets import fingerprint
from .inputs import _GEOMETRY_ONLY_PREFIX, _absolute, _number, _resource, _wire, _write


def _command(executable, work, program, config):
    return [str(_absolute(executable)), "--nogui", "--noprompt", "lua",
            (work / program).as_posix(), (work / config).as_posix()]


def native_inputs(seed_iob, carrier_pa, *, static_terms=(), regions=(), identify=fingerprint):
    """实际读取的响应分文件、碰撞表面和种子。缺失文件的出现也改变身份。"""
    paths = {Path(seed_iob), Path(carrier_pa)}
    paths.update(Path(p) for p,_ in static_terms)
    for region in regions:
        path = Path(region["path"])
        paths.add(path)
        if "boundary" in region:
            paths.add(Path(region["boundary"]))
        if path.suffix==".pa0":
            paths.update(path.with_suffix(f".pa{i}") for i in range(1,len(region["volts"])+1))
    paths.update(p.with_suffix(".pa-surf") for p in list(paths) if p.suffix in (".pa",".pa0"))
    return {str(p.resolve()):identify(p) if p.is_file() else None for p in sorted(paths)}


def programs(regional=False):
    names = ("flight.lua","launch.lua") + (("regional.lua",) if regional else ())
    return {name:sha256(files(__package__).joinpath(name).read_bytes()).hexdigest() for name in names}


def _encode(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuf":
            raise ValueError("SIMION 只接受实数数组")
        return {"dtype": value.dtype.str, "shape": value.shape, "values": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(type(value))


def _digest(values):
    return sha256(json.dumps(values, default=_encode, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def birth_binding(source):
    """Bind the one-based SIMION ordinals to the supplied ordered release, outside Lua arithmetic."""
    return "-- msdesign ordered births sha256 " + source.birth_digest


def preparation_key(executable, gem_text, voltages, convergence, *, identify=fingerprint):
    gem_text, voltages, convergence = _basis_inputs(gem_text, voltages, convergence)
    binary = _absolute(executable)
    return _digest((str(binary), identify(binary), gem_text, voltages, convergence,
                    files(__package__).joinpath("prepare.lua").read_text(encoding="ascii")))


def flight_key(executable, *, seed_iob, carrier_pa, source, planes=(), dependencies=None,
               identify=fingerprint, executable_identity=None, program_ids=None, **conditions):
    # Observation planes are extracted from retained steps and do not control this Fly.
    binary = _absolute(executable)
    terms = _static_terms(_absolute(carrier_pa), conditions.get("static_terms", ()),
                          conditions.get("rf"), conditions.get("regional", False))
    if "static_terms" in conditions:
        conditions["static_terms"] = terms
    if dependencies is None:
        dependencies = native_inputs(seed_iob, carrier_pa, identify=identify,
                                     static_terms=conditions.get("static_terms", ()),
                                     regions=conditions.get("regions", ()))
    return _digest((binary, executable_identity or identify(binary), _absolute(seed_iob), _absolute(carrier_pa),
                    dependencies, source.birth_digest, conditions,
                    program_ids or programs(conditions.get("regional", False))))


def _basis_inputs(projection, voltages, convergence):
    from .geometry import numbered_voltages

    if isinstance(projection, str):
        if projection.startswith(_GEOMETRY_ONLY_PREFIX):
            raise ValueError(projection.splitlines()[0])
        raise ValueError("须保留 GEM 与电势组的对应关系")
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
        raise ValueError("Refine 收敛电压须在 [1e-7, 1] V")
    return gem, values, convergence


def require_continuous_rf(rf):
    if type(rf) is not RFDrive or rf.stop_s is not None:
        raise ValueError("此 SIMION 飞行回调只支持单个连续射频模式")


def _static_terms(carrier, static_terms, rf, regional):
    if rf is not None:
        require_continuous_rf(rf)
    if sum((bool(regional), rf is not None, bool(static_terms))) > 1:
        raise ValueError("分区、射频、静态组合须独立使用")
    terms = tuple((_absolute(p), real64(v)) for p, v in static_terms)
    if len({carrier, *(p for p, _ in terms)}) != len(terms)+1:
        raise ValueError("静态响应不可重复或与背景相同")
    return terms


def prepare_command(executable, work, gem_text, *, electrode_voltages, convergence=1e-7):
    """准备一次独立原生 Refine。完成后得到 field.pa 和日志。"""
    work = _absolute(work)
    gem_text, electrode_voltages, convergence = _basis_inputs(gem_text, electrode_voltages, convergence)
    cfg = dict(gem=(work / "geometry.gem").as_posix(), raw=(work / "geometry.pa#").as_posix(),
               out=(work / "field.pa").as_posix(), voltages=electrode_voltages,
               convergence=convergence)
    _write(work / "geometry.gem", gem_text)
    _write(work / "prepare_config.lua", "return " + _wire(cfg) + "\n")
    _resource(work, "prepare.lua")
    return _command(executable, work, "prepare.lua", "prepare_config.lua")


def flight_command(executable, work, *, seed_iob, carrier_pa, source, duration_s,
                   static_terms=(), rf=None, origin_m=(0., 0., 0.), scale=1.,
                   max_step_s, probes_m=(), regional=False, quality=8):
    """准备一次原生 Fly，保留原始逐步回调和请求/完成标记。"""
    work = _absolute(work)
    seed = _absolute(seed_iob)
    carrier = _absolute(carrier_pa)
    static_terms = _static_terms(carrier, static_terms, rf, regional)
    if not seed.is_file() or not carrier.is_file():
        raise ValueError("需要可读的一实例 IOB 和载体 PA")
    if not (0 < max_step_s <= duration_s < float("inf") and 0 < scale < float("inf")):
        raise ValueError("飞行时长、步长和实例比例必须有限且为正")
    if regional and not (work / "regional.lua").is_file():
        raise ValueError("分区回调须独立提供")
    if len(origin_m) != 3:
        raise ValueError("实例原点须为三轴坐标")
    paths = {name: (work / filename).as_posix() for name, filename in
             (("iob", "run.iob"), ("program", "run.lua"), ("particles", "run.fly2"),
              ("started", "fly_started"), ("finished", "fly_completed"),
              ("probe_csv", "field_samples.csv"), ("raw_csv", "trajectory.csv"))}
    terms = [(path.as_posix(), factor) for path, factor in static_terms]
    if any(not Path(path).is_file() for path, _ in terms):
        raise ValueError("静态响应须是独立、可读的 PA")
    probes = []
    for point in probes_m:
        if len(point) != 3:
            raise ValueError("采样点须为三轴坐标")
        probes.append([*(1000. * np.asanyarray(point)), 1])

    if not len(source.particle_id):
        raise ValueError("原生 Fly 须有至少一个母粒子")
    charge = _number(source.species.charge_c / ELEMENTARY_CHARGE_C)
    mass = _number(source.species.mass_kg / ATOMIC_MASS_KG)
    lines = ["particles {", " coordinates = 0,"]
    for position, velocity in zip(source.position_m, source.velocity_m_s, strict=True):
        pos = ",".join(map(_number, position * 1e3))
        vel = ",".join(map(_number, velocity * 1e-3))
        lines.append(f" standard_beam {{ n=1, tob=0, mass={mass}, charge={charge},"
                     f" cwf=1, position=vector({pos}), velocity=vector({vel}) }},")
    lines.append("}")
    if carrier.suffix.lower() != ".pa":
        raise ValueError("Fly requires an ordinary carrier PA")
    carrier_dir = work / "carrier"
    carrier_dir.mkdir()
    working_pa = carrier_dir / "carrier.pa"
    copyfile(carrier, working_pa)
    sidecar = carrier.with_suffix(".pa-surf")
    if sidecar.exists():
        copyfile(sidecar, working_pa.with_suffix(".pa-surf"))
    cfg = dict(paths, seed=seed.as_posix(),
               domains=[dict(pa=working_pa.as_posix(), origin=np.asarray(origin_m)*1e3,
                             scale=scale, terms=terms)],
               births=source.time_s*1e6, velocities=source.velocity_m_s*1e-3,
               quality=quality, duration=duration_s*1e6, step=max_step_s*1e6,
               probes=probes, regional=regional)
    if rf is not None:
        cfg["rf"] = dict(amplitude=rf.polarity*rf.amplitude_v, omega=2*pi*rf.frequency_hz*1e-6,
                         epoch=rf.time_zero_s*1e6, phase=rf.phase_rad, waveform=rf.waveform)
    _write(work / "config.lua", birth_binding(source) + "\nreturn " + _wire(cfg) + "\n")
    _write(work / "run.fly2", "\n".join(lines) + "\n")
    _resource(work, "flight.lua", "run.lua")
    _resource(work, "launch.lua")
    return _command(executable, work, "launch.lua", "config.lua")


def basis_request(run, gem, voltages, convergence, *, executable_identity=None):
    voltages = dict(voltages)

    def materialize(work):
        # Current static and RF examples both write the grid and the refined PA.
        text = gem[0] if isinstance(gem, tuple) else gem.gem
        dimensions = text.split("pa_define(", 1)[1].split(",", 3)[:3]
        run.check_space({work: 2 * (56 + 8*prod(map(int, dimensions))) + len(text)})
        return prepare_command(run.simion, work, gem, electrode_voltages=voltages, convergence=convergence)
    key = preparation_key(run.simion, gem, voltages, convergence,
                          identify=run.fingerprint if executable_identity is None else lambda _: executable_identity)
    return key, materialize, "field.pa"


def flight_request(run, source, planes, *, namespace, regions=(), dependencies=None,
                   executable_identity=None, program_ids=None, **options):
    """Freeze mutable wire values once for both the key and the command."""
    regions, options = deepcopy((regions, options))
    key = flight_key(run.simion, source=source, regions=regions, dependencies=dependencies,
                     identify=run.fingerprint, executable_identity=executable_identity,
                     program_ids=program_ids, **options)
    def materialize(work):
        carrier = Path(options["carrier_pa"])
        sidecar = carrier.with_suffix(".pa-surf")
        copies = carrier.stat().st_size + (sidecar.stat().st_size if sidecar.exists() else 0)
        # Estimate using the requested step. Extra adaptive steps need a caller reserve.
        samples = len(source.particle_id) * (2 + ceil(options["duration_s"]/options["max_step_s"]))
        run.check_space({work: copies + 256*(samples + len(options.get("probes_m", ())))})
        if regions:
            from .regional import stage_regions

            stage_regions(work, regions)
        return flight_command(run.simion, work, source=source, **options)
    return f"{namespace}/{key}", materialize
