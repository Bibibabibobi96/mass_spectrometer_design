"""Verify two existing COMSOL plate solves and their independent cold reads."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from msdesign.adapters.comsol import verify_plate


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_pair(solve, reopen):
    if solve.resolve() == reopen.resolve():
        raise ValueError("The solve and cold read require distinct directories.")
    for directory, starts, mode in ((solve, 1, "plate-solve"), (reopen, 0, "plate-read")):
        trace = (directory / "process.log").read_text().splitlines()
        settings = (directory / "input.properties").read_text().splitlines()
        if (f"operation={mode}" not in settings
                or trace.count("MSDESIGN_COMSOL_SOLVE_START") != starts
                or trace.count("MSDESIGN_COMSOL_COMPLETE") != 1
                or (starts == 0 and not any(line.startswith("MSDESIGN_COMSOL_LOAD_NS=") for line in trace))):
            raise ValueError(f"Unexpected native process trace for {directory}.")
        stationaries = (directory / "batch.log").read_text().count("<---- Stationary Solver")
        if stationaries != starts:
            raise ValueError(f"Native solver trace is inconsistent for {directory}.")
    model_hash = _digest(solve / "plate.mph")
    if _digest(reopen / "input.mph") != model_hash:
        raise ValueError("The cold-read input is not the solved model.")
    original = verify_plate(solve / "plate.csv")
    readback = verify_plate(reopen / "plate.csv")
    if original != readback or any(
        _digest(solve / name) != _digest(reopen / name)
        for name in ("plate.csv", "plate-info.csv")
    ):
        raise ValueError("Cold-read samples or mesh summary differ from the solved extraction.")
    return {**asdict(original), "solved_model_sha256": model_hash,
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
