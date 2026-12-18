"""Drive installed electrodes in a bounded vacuum. Read stored fields and native particle states."""

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import numpy as np

from ...geometry.electrodes import definition_signature, members
from ...physics.quantities import array64, integer, real64
from ...physics.species import ELEMENTARY_CHARGE_C
from ...tracing.motion import SampledTrack
from .batch import _batch, _run_model, _settings
from .voltages import voltage_settings
from .terminal import WallBinding, _check_birth, _end


@dataclass(frozen=True)
class ElectrodeResult:
    time_s: np.ndarray
    probes_m: np.ndarray
    potential_v: np.ndarray
    field_v_m: np.ndarray
    walls: tuple[WallBinding, ...]
    tracks: tuple[SampledTrack, ...]


def _time_grid(times, events, epoch, step):
    # Integration resolves both sides of each switch. Never merge distinct waveform edges.
    end = times[-1]
    edges = np.asarray([t for t in events if 0 <= t <= end])
    eps = 4*np.spacing(max(abs(epoch), end))
    if (len(edges) > 1 and np.any(np.diff(edges) <= eps)) or step <= eps:
        raise ValueError("实验时钟精度不足以分辨驱动边沿或积分步长")
    grid = np.unique(np.r_[0., edges, end])
    guard = max(step*1e-4, 2*eps)
    extra = []
    for left, right in zip(grid, grid[1:]):
        if right-left > 2*guard:
            extra.extend((left+guard, right-guard))
        extra.extend(np.linspace(left, right, int(np.ceil((right-left)/step))+1)[1:-1])
    nodes = np.unique(np.r_[grid, extra])
    i = np.searchsorted(nodes, times)
    keep = (nodes[i]-times > eps) & (times-nodes[i-1] > eps)
    return np.unique(np.r_[nodes, times[keep]])


def _drive_inputs(nodes, drives, source, times_s, max_step_s):
    times = array64(times_s)
    step = real64(max_step_s)
    if (step <= 0 or times.ndim != 1 or times.size < 2 or times[0] != 0
            or not (np.diff(times) > 0).all() or not len(source.time_s)
            or not np.all(source.time_s == source.time_s[0])):
        raise ValueError("须指定同刻出生的非空母群、正步长及从零递增的相对输出时刻")
    epoch = float(source.time_s[0])
    plan = voltage_settings(drives, nodes, epoch_s=epoch, window_s=(epoch, epoch+times[-1]))
    times = _time_grid(times, plan.events_s, epoch, step)
    charge = source.species.charge_c/ELEMENTARY_CHARGE_C
    if charge == 0 or abs(charge-round(charge)) > 1e-12:
        raise ValueError("参考离子须有非零整数电荷态")
    birth = np.c_[source.position_m, source.velocity_m_s]
    settings = dict(count=len(nodes), step=step, times=" ".join(map(str, times.tolist())),
                    charge=round(charge), mass=source.species.mass_kg, birth_digest=source.birth_digest,
                    birth=";".join(",".join(map(str, row)) for row in birth.tolist()), **plan.potentials)
    settings.update({"label."+tag: json.dumps("/".join(key))[1:-1]
                     for key, tag in nodes.items()})
    settings.update({"var."+name: v for name, v in plan.variables.items()})
    settings.update({"par."+name: v for name, v in plan.parameters.items()})
    settings.update({"table."+name: ";".join(f"{t},{v}" for t, v in pairs)
                     for name, pairs in plan.tables.items()})
    return settings


def _read_arrays(data, cfg, npoints):
    t, field, track = (np.array(data[k], dtype=float) for k in ("time_s", "field", "track"))
    times = np.fromstring(cfg["times"], sep=" ")
    ft = np.array(data["field_time_s"])
    if (ft.shape != times.shape or not np.allclose(ft, times, rtol=1e-12, atol=0)
            or field.shape != (4, len(times), npoints)
            or not np.isfinite(field).all() or not np.isfinite(track).all()
            or t.shape != times.shape or not np.allclose(t, times, rtol=1e-12, atol=0)):
        raise ValueError("瞬态电场、粒子或求解时钟不对应")
    return t, field, track


def _run_drive(scope, bin_dir, version, settings, model, operation, check):
    settings = {**settings, "operation": operation}
    return _run_model(scope, bin_dir, version, operation=operation, parameters=settings,
                      build=partial(_batch, settings=settings), readback=check, input_model=model,
                      space_bytes=256 << 20, source_name="DriveRun")


def _inputs(geometry, drives, source, bounds_m, mesh_level, probes_m, times_s, max_step_s):
    bodies = members(geometry)
    groups = tuple(dict.fromkeys((inst, e.group) for inst, e in bodies))
    nodes = {k: f"group{i}" for i, k in enumerate(groups)}
    bounds, probes = array64(bounds_m), array64(probes_m)
    level = integer(mesh_level)
    if (bounds.shape != (2, 3) or np.any(bounds[0] >= bounds[1]) or not 1 <= level <= 9
            or probes.ndim != 2 or not len(probes) or probes.shape[1] != 3):
        raise ValueError("须指定真空域的两角、网格级别和三维场探针")
    lo, hi = bounds
    for points in (probes, source.position_m, *(e.body.bounds_m for _, e in bodies)):
        if not (np.all(lo < points) and np.all(points < hi)):
            raise ValueError("电极、出生和探针须在计算域内")
    settings = _drive_inputs(nodes, drives, source, times_s, max_step_s)
    settings.update(definition=definition_signature((geometry, ())), mesh=level, bodies=len(bodies),
                    probes=";".join(",".join(map(str, row)) for row in probes.tolist()),
                    origin=",".join(map(str, lo.tolist())), size=",".join(map(str, (hi-lo).tolist())))
    for i, (inst, e) in enumerate(bodies):
        settings[f"body{i}"] = nodes[inst, e.group]
        settings[f"wall{i}"] = inst+"/"+e.body.name
    return settings


def solve_electrodes(scope, bin_dir, version, geometry_work, geometry, drives, source, *,
                     bounds_m, mesh_level, probes_m, times_s, max_step_s):
    """Use one verified geometry, a simultaneous release and one experiment-clock DriveTable."""
    work = Path(geometry_work)
    cfg = _inputs(geometry, drives, source, bounds_m, mesh_level, probes_m, times_s, max_step_s)
    shape = _settings(work, "geometry-build")
    if shape["definition"] != cfg["definition"] or int(shape["grids"]):
        raise ValueError("已构建的实体与本次电极定义不符")
    return _run_drive(scope, bin_dir, version, cfg, work/"geometry.mph", "electrode-solve",
                      lambda w: _result(w, cfg, source))


def read_electrodes(scope, bin_dir, version, work, source):
    """Open a copy of the saved native solution. Never solve or mutate the original."""
    work = Path(work)
    cfg = _bound(work, source)
    return _run_drive(scope, bin_dir, version, cfg, work/"drive.mph", "electrode-read",
                      lambda w: _result(w, cfg, source))


def _bound(work, source, *alternatives):
    cfg = _settings(work, "electrode-solve", *alternatives)
    if cfg["birth_digest"] != source.birth_digest:
        raise ValueError("原始出生与实体追踪不符")
    return cfg


def electrode_result(work, source):
    """Read the recorded arrays from a solve or a re-opened solution, without COMSOL."""
    work = Path(work)
    return _result(work, _bound(work, source, "electrode-read"), source)


def _result(work, cfg, source):
    data = json.loads((work/"drive.json").read_text(encoding="ascii"))
    probes = np.array([s.split(",") for s in cfg["probes"].split(";")], dtype=float)
    t, field, rows = _read_arrays(data, cfg, len(probes))
    count = int(cfg["bodies"])
    walls = tuple(WallBinding(f"impact{i}", tuple(faces), "Freeze",
                              "electrode" if i < count else "outer",
                              tuple(cfg[f"wall{i}"].split("/")) if i < count else ("vacuum", "outer"))
                  for i, faces in enumerate(data["faces"]))
    faces = [f for wall in walls for f in wall.faces]
    if (len(walls) != count+1 or len(walls[-1].faces) != 6 or len(faces) != len(set(faces))
            or rows.shape != (13, len(source.particle_id), len(t))):
        raise ValueError("实体壁面、粒子或原生时刻数不对应")
    if not np.all(rows[0] == np.arange(1, len(source.particle_id)+1)[:, None]):
        raise ValueError("原生 pidx 与出生顺序不符")
    _check_birth(rows[:, :, 0].T, source)
    epoch = float(source.time_s[0])
    tracks = []
    for pid, row in zip(source.particle_id, rows.transpose(1, 0, 2), strict=True):
        # cpt.fs is the final status even on earlier frames. Trim the frozen tail at cpt.st.
        if row[7, -1] not in (1, 2):
            raise ValueError("实体追踪应当在飞或冻结")
        end = _end(pid, row[:, -1].tolist(), walls, epoch, 0., t[-1], None, complete=True)
        if row[7, -1] == 2 and not end.boundary:
            raise ValueError("冻结粒子缺失壁面证据")
        keep = t+epoch < end.stop_s
        states = np.c_[row[1:7, keep], row[1:7, -1]].T
        tracks.append(SampledTrack(np.r_[t[keep]+epoch, end.stop_s], states[:, :3], states[:, 3:], end))
    return ElectrodeResult(t+epoch, probes, field[0], np.moveaxis(field[1:], 0, -1), walls, tuple(tracks))
