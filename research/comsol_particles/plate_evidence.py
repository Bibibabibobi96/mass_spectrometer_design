"""Verify two existing COMSOL plate solves and their independent cold reads."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from msdesign.adapters.comsol.plate import read_plate_pair
from msdesign.store.assets import verify_copy
from msdesign.fields.plates import Plate


REFERENCE_PLATE = Plate(.01, .02, 100., 0.)


@dataclass(frozen=True)
class PlateCheck:
    mesh_level: int
    tetrahedra: int
    max_potential_error_v: float
    max_field_error_v_m: float


def verify_plate(samples, plate):
    level, elements, rows = samples
    data = np.asarray(rows)
    potential, field = plate.reference(data[:, :3], axis=0)
    dv = float(np.max(abs(data[:, 3]-potential)))
    de = float(np.max(abs(data[:, 4:]-field)))
    if dv > 1e-8 or de > 1e-5:
        raise ValueError(f"Plate errors exceed tolerance, potential {dv:g} V, field {de:g} V/m")
    return PlateCheck(level, elements, dv, de)


def audit_pair(solve, reopen, *, plate=REFERENCE_PLATE):
    model_identity, samples = read_plate_pair(solve, reopen, plate, verify_copy=verify_copy)
    original = verify_plate(samples, plate)
    return {**asdict(original), "solved_model_identity": model_identity,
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
