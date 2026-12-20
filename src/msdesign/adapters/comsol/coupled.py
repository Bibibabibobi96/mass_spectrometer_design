"""Bidirectional thermal emission in a prepared COMSOL model, one study per solve."""
from functools import partial
import json
from pathlib import Path

from ...physics.quantities import integer, real64
from .batch import _batch, _run_model, _settings


def _evaluate(scope, bin_dir, version, model, cfg, operation):
    def readback(work):
        data = json.loads((work/"coupled.json").read_bytes())
        return tuple(real64(data[k]) for k in ("current_a", "minimum_y_m", "minimum_v"))

    settings = dict(cfg, operation=operation)
    return _run_model(scope, bin_dir, version, operation=operation, parameters=settings,
                      build=partial(_batch, settings=settings), readback=readback, input_model=model,
                      space_bytes=256 << 20, source_name="CoupledRun")


def solve_emission(scope, bin_dir, version, model, *, richardson_a_m2_k2, iterations):
    """Use the declared thermal emission and electrostatic coupling in the supplied MPH."""
    emission, steps = real64(richardson_a_m2_k2), integer(iterations)
    if emission <= 0 or steps < 1:
        raise ValueError("Expected positive emission factor and coupling iterations")
    return _evaluate(scope, bin_dir, version, model, dict(emission=emission, iterations=steps), "coupled-solve")


def read_emission(scope, bin_dir, version, work):
    work = Path(work)
    cfg = _settings(work, "coupled-solve")
    return _evaluate(scope, bin_dir, version, work/"coupled.mph", cfg, "coupled-read")
