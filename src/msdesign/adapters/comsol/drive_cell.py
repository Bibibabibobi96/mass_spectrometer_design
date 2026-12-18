"""Native transient verification cell with one reference particle and ordered electrodes."""

from functools import partial
import json
from pathlib import Path

import numpy as np

from ...physics.quantities import real64
from ...physics.species import ELEMENTARY_CHARGE_C
from .batch import _batch, _run_model, _settings
from .voltages import voltage_settings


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


def _solve_inputs(groups, drives, source, width_m, gap_m, times_s, max_step_s):
    groups = tuple(groups)
    nodes = {k: f"plate{i}" for i, k in enumerate(groups)}
    times = np.asarray(times_s, dtype=float)
    width, gap, step = map(real64, (width_m, gap_m, max_step_s))
    if (len(groups) < 2 or len(groups) != len(nodes) or min(width, gap, step) <= 0
            or len(source.time_s) != 1 or times.ndim != 1 or times.size < 2 or times[0] != 0
            or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
        raise ValueError("参考间隙需要有序电极、正尺寸和步长、单粒子及从零递增的相对输出时刻")
    epoch = float(source.time_s[0])
    plan = voltage_settings(drives, nodes, epoch_s=epoch, window_s=(epoch, epoch+times[-1]))
    times = _time_grid(times, plan.events_s, epoch, step)
    charge = source.species.charge_c/ELEMENTARY_CHARGE_C
    if charge == 0 or abs(charge-round(charge)) > 1e-12:
        raise ValueError("参考离子须有非零整数电荷态")
    settings = dict(count=len(groups), width=width, gap=gap, step=step,
                    times=" ".join(map(str, times.tolist())), charge=round(charge),
                    mass=source.species.mass_kg, birth_digest=source.birth_digest, birth=",".join(map(str, np.r_[
                        source.position_m[0], source.velocity_m_s[0]].tolist())), **plan.potentials)
    settings.update({"label."+tag: json.dumps("/".join(key))[1:-1]
                     for key, tag in nodes.items()})
    settings.update({"var."+name: v for name, v in plan.variables.items()})
    settings.update({"par."+name: v for name, v in plan.parameters.items()})
    settings.update({"table."+name: ";".join(f"{t},{v}" for t, v in pairs)
                     for name, pairs in plan.tables.items()})
    return settings


def _cell(scope, bin_dir, version, settings, model):
    operation = "drive-solve" if model is None else "drive-read"
    settings = {**settings, "operation": operation}

    def check(work):
        result = json.loads((work/"drive.json").read_text(encoding="ascii"))
        t, field, track = (np.array(result[k], dtype=float) for k in ("time_s", "field", "track"))
        times = np.fromstring(settings["times"], sep=" ")
        ft = np.array(result["field_time_s"])
        if (ft.shape != times.shape or not np.allclose(ft, times, rtol=1e-12, atol=0)
                or field.shape != (4, len(times), 2*int(settings["count"])-1) or track.shape != (6, len(times))
                or not np.array_equal(track[:, 0], np.fromstring(settings["birth"], sep=","))
                or not np.isfinite(field).all() or not np.isfinite(track).all()
                or t.shape != times.shape or not np.allclose(t, times, rtol=1e-12, atol=0)):
            raise ValueError("瞬态电场、参考粒子初态或求解时钟不对应")
        return t, field, track

    return _run_model(scope, bin_dir, version, operation=operation, parameters=settings,
                      build=partial(_batch, settings=settings), readback=check, input_model=model,
                      space_bytes=256 << 20, source_name="DriveRun")


def solve_cell(scope, bin_dir, version, groups, drives, source, *, width_m, gap_m, times_s, max_step_s):
    """Return local times, V/Ex/Ey/Ez at plates and midpoints, and xyz/vxyz in SI."""
    inputs = _solve_inputs(groups, drives, source, width_m, gap_m, times_s, max_step_s)
    return _cell(scope, bin_dir, version, inputs, None)


def read_cell(scope, bin_dir, version, work):
    """Re-evaluate the saved solution on a copy, without rebuilding or solving."""
    work = Path(work)
    return _cell(scope, bin_dir, version, _settings(work, "drive-solve"), work/"drive.mph")
