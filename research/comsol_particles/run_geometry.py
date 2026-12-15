"""Build or cold-reopen the demonstration instrument geometry without a solver."""

import argparse
import json
from pathlib import Path

from msdesign.adapters.comsol import compiled_class, batch_key
from msdesign.adapters.comsol.geometry import geometry_run, projection, verify_geometry
from msdesign.execution import Run
from research.oa_single_reflection_tof.run import demonstration


def run_geometry(run, bin_dir, cache, version, *, input_model=None):
    instrument, _ = demonstration()
    bytecode = compiled_class(run,bin_dir,cache,version,"GeometryRun")
    action = "prepare" if input_model is None else "read"
    settings, _ = projection(instrument)
    key = batch_key(bin_dir,bytecode,version,"oa-tof-geometry",settings,input_model)

    def prepare(work):
        return geometry_run(bin_dir, bytecode, work, instrument, input_model=input_model).argv

    def validate(work):
        verify_geometry(work / "geometry.csv", instrument)
        if input_model is None and not (work / "geometry.mph").is_file():
            raise ValueError("The geometry build did not save its MPH.")

    result = run.native(action, key, prepare, validate=validate)
    return result, verify_geometry(result / "geometry.csv", instrument)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("version")
    parser.add_argument("--input-model", type=Path)
    args = parser.parse_args()
    if not (args.batch / "index.sqlite").is_file():
        parser.error("Provide the existing batch root.")
    result, summary = run_geometry(Run(args.batch), args.bin, args.cache, args.version,
                                   input_model=args.input_model)
    print(json.dumps({"directory": str(result), **summary}))
