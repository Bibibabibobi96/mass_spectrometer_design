"""Native transient verification cell with a simultaneous release and ordered electrodes."""

import json
from pathlib import Path

import numpy as np

from ...physics.quantities import array64, immutable, integer, real64
from ...tracing.motion import MotionOrigin, SampledTrack
from ...tracing.terminal import ParticleStatus, StopReason, TrackEnd
from .batch import _settings
from .drive import _drive_inputs, _read_arrays, _run_drive


def _interior(positions, width, length):
    limits = (float(width), float(width), length)
    if not np.all((0 < positions) & (positions < limits)):
        raise ValueError("Reference trajectory must stay inside the outer cell")


def _solve_inputs(groups, drives, source, width_m, gap_m, times_s, max_step_s, magnetic_field=None, *,
                  max_particle_step_s=None, mesh_level=8):
    groups = tuple(groups)
    nodes = {k: f"plate{i}" for i, k in enumerate(groups)}
    width, level = real64(width_m), integer(mesh_level)
    gaps = array64(gap_m)
    if gaps.ndim == 0:
        gaps = np.repeat(gaps, len(groups)-1)
    if (len(groups) < 2 or len(groups) != len(nodes) or width <= 0 or not 1 <= level <= 9
            or gaps.shape != (len(groups)-1,) or np.any(gaps <= 0)):
        raise ValueError("Specify ordered electrodes, positive gaps and a mesh level from 1 to 9")
    if len(np.unique(source.time_s)) != 1:
        raise ValueError("Reference cell requires one simultaneous release")
    edges = np.r_[0., np.cumsum(gaps)]
    _interior(source.position_m, width, edges[-1])
    return dict(width=width, edges=",".join(map(str, edges)), mesh=level,
                **_drive_inputs(nodes, drives, source, times_s, max_step_s, magnetic_field,
                                max_particle_step_s=max_particle_step_s))


def _result(work, settings):
    data = json.loads((work/"drive.json").read_text(encoding="ascii"))
    t, field, track = _read_arrays(data, settings, 2*int(settings["count"])-1)
    births = np.array([np.fromstring(row, sep=",") for row in settings["birth"].split(";")])
    if "edges" in settings:
        length = float(settings["edges"].split(",")[-1])
        if track.shape != (11, len(births), len(t)):
            raise ValueError("Reference particle data shape mismatch")
        if (not np.all(track[0] == np.arange(1, len(births)+1)[:, None])
                or not np.all(track[7] == 1) or not np.all(track[10] == 0)
                or not np.allclose(track[8], float(settings["mass"]), rtol=2e-14, atol=0)
                or not np.all(track[9] == int(settings["charge"]))):
            raise ValueError("Particle identity, release, species or in-flight state mismatch")
        track = track[1:7]
    else:
        # A retained single-ion result predating native slot and release readback.
        length = float(settings["gap"])*(int(settings["count"])-1)
        track = track[:, None, :]
    if track.shape != (6, len(births), len(t)) or not np.array_equal(track[:, :, 0].T, births):
        raise ValueError("Reference particle initial state mismatch")
    _interior(track[:3].T, settings["width"], length)
    return immutable(t), immutable(field), immutable(track)


def cell_result(work, source):
    """Read retained samples only, without invoking the commercial solver or opening a model."""
    work = Path(work)
    cfg = _settings(work, "drive-solve", "drive-read")
    if cfg["birth_digest"] != source.birth_digest:
        raise ValueError("Reference gap birth mismatch")
    return _result(work, cfg)


def cell_tracks(work, source, *, trial=None):
    """Recover full experiment-clock histories for the verified, still active population."""
    work = Path(work)
    cfg = _settings(work, "drive-solve", "drive-read")
    if "edges" not in cfg or cfg["birth_digest"] != source.birth_digest:
        raise ValueError("Require native identity and status for this release")
    t, field, states = _result(work, cfg)
    stamps = immutable(t+source.time_s[0])
    origin = MotionOrigin(source, trial)
    tracks = []
    for pid, row in zip(source.particle_id, states.transpose(1, 2, 0), strict=True):
        end = TrackEnd.at_state(pid, StopReason.DURATION, stamps[-1], row[-1, :3], row[-1, 3:],
                                status=ParticleStatus.ACTIVE)
        tracks.append(SampledTrack(stamps, row[:, :3], row[:, 3:], end, origin=origin))
    return stamps, field, tuple(tracks)


def _cell(scope, bin_dir, version, settings, model):
    operation = "drive-solve" if model is None else "drive-read"
    return _run_drive(scope, bin_dir, version, settings, model, operation, lambda work: _result(work, settings))


def solve_cell(scope, bin_dir, version, groups, drives, source, *, width_m, gap_m, times_s, max_step_s,
               magnetic_field=None, max_particle_step_s=None, mesh_level=8):
    """Return local times, V/Ex/Ey/Ez at plates and midpoints, and (xyz/vxyz, particle, time) in SI."""
    inputs = _solve_inputs(groups, drives, source, width_m, gap_m, times_s, max_step_s, magnetic_field,
                           max_particle_step_s=max_particle_step_s, mesh_level=mesh_level)
    return _cell(scope, bin_dir, version, inputs, None)


def read_cell(scope, bin_dir, version, work):
    """Re-evaluate the saved solution on a copy, without rebuilding or solving."""
    work = Path(work)
    return _cell(scope, bin_dir, version, _settings(work, "drive-solve"), work/"drive.mph")
