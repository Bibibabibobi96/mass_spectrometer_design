"""Bidirectional thermal emission in a prepared COMSOL model, one study per solve."""
from functools import partial
import json
from pathlib import Path

import numpy as np

from ...physics.quantities import array64, boolean, immutable, integer, real64
from .batch import _batch, _run_model, _settings


def _evaluate(scope, bin_dir, version, model, cfg, operation, axis=None):
    def readback(work):
        data = json.loads((work/"coupled.json").read_bytes())
        values = tuple(real64(data[k]) for k in ("current_a", "minimum_y_m", "minimum_v"))
        if axis is None:
            return values
        profile = array64(data["profile"])
        if profile.shape != (2, len(axis)):
            raise ValueError("Incomplete potential and force samples")
        return (*values, immutable(np.column_stack((axis, profile.T))))

    settings = dict(cfg, operation=operation)
    if axis is not None:
        settings["stations"] = ",".join(map(str, axis))
    return _run_model(scope, bin_dir, version, operation=operation, parameters=settings,
                      build=partial(_batch, settings=settings), readback=readback, input_model=model,
                      space_bytes=256 << 20, source_name="CoupledRun")


def solve_emission(scope, bin_dir, version, model, *, richardson_a_m2_k2, iterations,
                   emission_sites, velocity_samples, recover_field, max_step_s, initial_limit=None):
    """Specify release positions, velocities per position and feedback iterations independently."""
    settings = dict(emission=real64(richardson_a_m2_k2), iterations=integer(iterations),
                    emission_sites=integer(emission_sites), velocity_samples=integer(velocity_samples))
    if min(settings.values()) <= 0:
        raise ValueError("Expected positive emission factor, sampling counts and coupling iterations")
    step = real64(max_step_s)
    if step <= 0:
        raise ValueError("Expected a positive particle step cap")
    limit = str(step)
    if initial_limit is not None:
        until, early = map(real64, initial_limit)
        if until <= 0 or not 0 < early < step:
            raise ValueError("Provide a positive end time and a tighter initial step cap")
        limit = f"if(t<{until}[s],{early},{step})"
    settings.update(step_limit=limit, recover="ppr" if boolean(recover_field) else "raw")
    return _evaluate(scope, bin_dir, version, model, settings, "coupled-solve")


def read_emission(scope, bin_dir, version, work, *, axis_y_m=None):
    """Optionally include (y, V, applied Ey) at x=z=0, in SI, for the last field solution."""
    work = Path(work)
    cfg = _settings(work, "coupled-solve")
    if not {"emission_sites", "velocity_samples", "recover", "step_limit"} <= cfg.keys():
        raise ValueError("Missing thermionic sampling or solver conditions in the original solve")
    axis = None if axis_y_m is None else array64(axis_y_m)
    if axis is not None and (axis.ndim != 1 or not axis.size or np.any(np.diff(axis) <= 0)):
        raise ValueError("Specify increasing axial sample positions")
    return _evaluate(scope, bin_dir, version, work/"coupled.mph", cfg, "coupled-read", axis)
