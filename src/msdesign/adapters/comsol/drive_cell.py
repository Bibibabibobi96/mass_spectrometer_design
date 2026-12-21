"""Native transient verification cell with one reference particle and ordered electrodes."""

import json
from pathlib import Path

import numpy as np

from ...physics.quantities import immutable, real64
from .batch import _settings
from .drive import _drive_inputs, _read_arrays, _run_drive


def _interior(positions, width, gap, count):
    limits = (float(width), float(width), float(gap)*(int(count)-1))
    if not np.all((0 < positions) & (positions < limits)):
        raise ValueError("Reference trajectory must stay inside the outer cell")


def _solve_inputs(groups, drives, source, width_m, gap_m, times_s, max_step_s, magnetic_field=None, *,
                  max_particle_step_s=None):
    groups = tuple(groups)
    nodes = {k: f"plate{i}" for i, k in enumerate(groups)}
    width, gap = map(real64, (width_m, gap_m))
    if len(groups) < 2 or len(groups) != len(nodes) or min(width, gap) <= 0 or len(source.time_s) != 1:
        raise ValueError("Reference gap needs ordered electrodes, positive dimensions and one ion")
    _interior(source.position_m, width, gap, len(groups))
    return dict(width=width, gap=gap, **_drive_inputs(nodes, drives, source, times_s, max_step_s, magnetic_field,
                                                     max_particle_step_s=max_particle_step_s))


def _result(work, settings):
    data = json.loads((work/"drive.json").read_text(encoding="ascii"))
    t, field, track = _read_arrays(data, settings, 2*int(settings["count"])-1)
    if track.shape != (6, len(t)) or not np.array_equal(track[:, 0], np.fromstring(settings["birth"], sep=",")):
        raise ValueError("Reference particle initial state mismatch")
    _interior(track[:3].T, settings["width"], settings["gap"], settings["count"])
    return immutable(t), immutable(field), immutable(track)


def cell_result(work, source):
    """Read retained samples only, without invoking the commercial solver or opening a model."""
    work = Path(work)
    cfg = _settings(work, "drive-solve", "drive-read")
    if len(source.time_s) != 1 or cfg["birth_digest"] != source.birth_digest:
        raise ValueError("Reference gap birth mismatch")
    return _result(work, cfg)


def _cell(scope, bin_dir, version, settings, model):
    operation = "drive-solve" if model is None else "drive-read"
    return _run_drive(scope, bin_dir, version, settings, model, operation, lambda work: _result(work, settings))


def solve_cell(scope, bin_dir, version, groups, drives, source, *, width_m, gap_m, times_s, max_step_s,
               magnetic_field=None, max_particle_step_s=None):
    """Return local times, V/Ex/Ey/Ez at plates and midpoints, and xyz/vxyz in SI."""
    inputs = _solve_inputs(groups, drives, source, width_m, gap_m, times_s, max_step_s, magnetic_field,
                           max_particle_step_s=max_particle_step_s)
    return _cell(scope, bin_dir, version, inputs, None)


def read_cell(scope, bin_dir, version, work):
    """Re-evaluate the saved solution on a copy, without rebuilding or solving."""
    work = Path(work)
    return _cell(scope, bin_dir, version, _settings(work, "drive-solve"), work/"drive.mph")
