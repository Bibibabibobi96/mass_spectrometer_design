"""Run a COMSOL plate solve or cold read through the authorized batch index."""
import argparse
from dataclasses import asdict
from pathlib import Path

from msdesign.adapters.comsol import compiled_class, batch_key, plate_run
from msdesign.fields.plates import Plate
from research.comsol_particles.plate_evidence import REFERENCE_PLATE, verify_plate
from msdesign.execution import Run


def run_plate(run, bin_dir, cache, version, *, plate=REFERENCE_PLATE, mesh_level=None,
              input_model=None, space_bytes=None):
    if (mesh_level is None) == (input_model is None):
        raise ValueError("Choose either a plate mesh level or one solved MPH.")
    if mesh_level is not None and (type(mesh_level) is not int or not 1 <= mesh_level <= 9):
        raise ValueError("COMSOL automatic mesh level must be an integer from 1 to 9.")
    digest = run.fingerprint(input_model) if input_model is not None else None
    bytecode = compiled_class(run,bin_dir,cache,version)
    action = "solve" if input_model is None else "read"
    key = batch_key(bin_dir, bytecode, version, f"plate-{action}",
                    {**asdict(plate), "mesh_level": mesh_level}, input_identity=digest)

    def prepare(work):
        return plate_run(bin_dir, bytecode, work, plate=plate, mesh_level=mesh_level,
                         input_model=input_model, input_identity=digest,
                         fingerprint_model=run.fingerprint).argv

    def validate(work):
        check = verify_plate(work / "plate.csv", plate)
        if action == "solve" and check.mesh_level != mesh_level:
            raise ValueError("The saved mesh level differs from the requested level.")

    if input_model is not None:
        space_bytes = max(space_bytes or 0, Path(input_model).stat().st_size)
    return run.native(action, key, prepare, validate=validate, space={run.root: space_bytes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("version")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mesh-level", type=int)
    mode.add_argument("--input-model", type=Path)
    for name, value in asdict(REFERENCE_PLATE).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    parser.add_argument("--space-bytes", type=int)
    args = parser.parse_args()
    if not (args.batch / "index.sqlite").is_file():
        parser.error("Provide the existing authorized batch root.")
    print(run_plate(Run(args.batch), args.bin, args.cache, args.version,
                    plate=Plate(**{name: getattr(args, name) for name in asdict(REFERENCE_PLATE)}),
                    mesh_level=args.mesh_level, input_model=args.input_model,
                    space_bytes=args.space_bytes))
