"""Run a COMSOL plate solve or cold read through the authorized batch index."""
import argparse
from dataclasses import asdict
from pathlib import Path

from msdesign.adapters.comsol import plate as comsol_plate
from msdesign.fields.plates import Plate
from research.comsol_particles.plate_evidence import REFERENCE_PLATE, verify_plate
from msdesign.execution import Run
from msdesign.store.index import has_index


def run_plate(run, bin_dir, version, *, plate=REFERENCE_PLATE, mesh_level=None,
              input_model=None, space_bytes=None):
    scope = run.scope("read" if input_model is not None else "solve", compile_first=True)
    work, samples = comsol_plate.sample_plate(scope, bin_dir, version, plate=plate,
                                           mesh_level=mesh_level, input_model=input_model, space_bytes=space_bytes)
    verify_plate(samples, plate)
    return work


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("version")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mesh-level", type=int)
    mode.add_argument("--input-model", type=Path)
    for name, value in asdict(REFERENCE_PLATE).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    parser.add_argument("--space-bytes", type=int)
    args = parser.parse_args()
    if not has_index(args.batch):
        parser.error("Provide the existing authorized batch root.")
    print(run_plate(Run(args.batch), args.bin, args.version,
                    plate=Plate(**{name: getattr(args, name) for name in asdict(REFERENCE_PLATE)}),
                    mesh_level=args.mesh_level, input_model=args.input_model,
                    space_bytes=args.space_bytes))
