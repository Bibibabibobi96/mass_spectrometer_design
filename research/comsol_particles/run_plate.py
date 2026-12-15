"""Run a COMSOL plate solve or cold read through the authorized batch index."""
import argparse
import json
from pathlib import Path

from msdesign.adapters.comsol import compiled_class, batch_key, plate_run, verify_plate
from msdesign.execution import Run


def run_plate(run, bin_dir, cache, version, *, mesh_level=None, input_model=None):
    if (mesh_level is None) == (input_model is None):
        raise ValueError("Choose either a plate mesh level or one solved MPH.")
    bytecode = compiled_class(run,bin_dir,cache,version)
    action = "solve" if input_model is None else "read"
    key = batch_key(bin_dir,bytecode,version,"plate",mesh_level,input_model)

    def prepare(work):
        return plate_run(bin_dir, bytecode, work, mesh_level=mesh_level, input_model=input_model).argv

    def validate(work):
        verify_plate(work / "plate.csv")
        if action == "solve" and not (work / "plate.mph").is_file():
            raise ValueError("The solve did not save its MPH.")

    return run.native(action, key, prepare, validate=validate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("version")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mesh-level", type=int)
    mode.add_argument("--input-model", type=Path)
    args = parser.parse_args()
    if not (args.batch / "index.sqlite").is_file():
        parser.error("Provide the existing authorized batch root.")
    print(run_plate(Run(args.batch), args.bin, args.cache, args.version,
                    mesh_level=args.mesh_level, input_model=args.input_model))
