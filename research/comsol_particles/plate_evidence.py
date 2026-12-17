"""Verify two existing COMSOL plate solves and their independent cold reads."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from msdesign.adapters.comsol import read_plate
from msdesign.fields.plates import Plate
from msdesign.store.assets import asset


REFERENCE_PLATE = Plate(.01, .02, 100., 0.)


@dataclass(frozen=True)
class PlateCheck:
    mesh_level: int
    tetrahedra: int
    max_potential_error_v: float
    max_field_error_v_m: float


def verify_plate(path, plate):
    level, elements, rows = read_plate(path, plate)
    data = np.asarray(rows)
    potential, field = plate.reference(data[:, :3], axis=0)
    dv = float(np.max(abs(data[:, 3]-potential)))
    de = float(np.max(abs(data[:, 4:]-field)))
    if dv > 1e-8 or de > 1e-5:
        raise ValueError(f"平行板偏差超差，电势 {dv:g} V，场 {de:g} V/m")
    return PlateCheck(level, elements, dv, de)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_pair(solve, reopen, *, plate=REFERENCE_PLATE):
    if solve.resolve() == reopen.resolve():
        raise ValueError("The solve and cold read require distinct directories.")
    for directory, starts, mode in ((solve, 1, "plate-solve"), (reopen, 0, "plate-read")):
        trace = (directory / "process.log").read_text().splitlines()
        settings = dict(line.split("=", 1) for line in (directory / "input.properties").read_text().splitlines())
        if (settings.get("operation") != mode
                or trace.count("MSDESIGN_COMSOL_SOLVE_START") != starts
                or trace.count("MSDESIGN_COMSOL_COMPLETE") != 1
                or (starts == 0 and not any(line.startswith("MSDESIGN_COMSOL_LOAD_NS=") for line in trace))):
            raise ValueError(f"Unexpected native process trace for {directory}.")
        stationaries = (directory / "batch.log").read_text().count("<---- Stationary Solver")
        if stationaries != starts:
            raise ValueError(f"Native solver trace is inconsistent for {directory}.")
        if starts:
            mesh_level = int(settings["mesh_level"])
    input_identity = settings.get("input_identity")
    if input_identity and input_identity.startswith("managed:"):
        asset(solve.parent, solve.name, kind="solve")
        asset(reopen.parent, reopen.name, kind="read")
        model_identity = f"managed:{solve.name}/plate.mph"
        if solve.parent.resolve() != reopen.parent.resolve():
            raise ValueError("The managed solve and cold read must belong to the same batch.")
    else:
        model_identity = _digest(solve / "plate.mph")
    if input_identity is None:
        # Original attempts predate staging receipts and retain their raw input.
        input_identity = _digest(reopen / "input.mph")
    if input_identity != model_identity:
        raise ValueError("The cold-read input is not the solved model.")
    original = verify_plate(solve / "plate.csv", plate)
    readback = verify_plate(reopen / "plate.csv", plate)
    if original.mesh_level != mesh_level or original != readback or any(
        (solve / name).read_bytes() != (reopen / name).read_bytes()
        for name in ("plate.csv", "plate-info.csv")
    ):
        raise ValueError("Cold-read samples or mesh summary differ from the solved extraction.")
    model_evidence = ("solved_model_identity" if model_identity.startswith("managed:") else "solved_model_sha256")
    return {**asdict(original), model_evidence: model_identity,
            "solve_starts": 1, "cold_read_solve_starts": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coarse_solve", "coarse_read", "fine_solve", "fine_read"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    coarse = audit_pair(args.coarse_solve, args.coarse_read)
    fine = audit_pair(args.fine_solve, args.fine_read)
    if coarse["tetrahedra"] >= fine["tetrahedra"]:
        parser.error("Expected strictly increasing mesh size.")
    print(json.dumps({"coarse": coarse, "fine": fine}, indent=2))
