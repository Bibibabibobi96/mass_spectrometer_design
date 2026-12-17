"""Build or cold-reopen the demonstration layout geometry without a solver."""

import argparse
import json
from pathlib import Path

from msdesign.adapters.comsol import compiled_class, batch_key
from msdesign.adapters.comsol.geometry import geometry_result, geometry_run, projection
from msdesign.execution import Run
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import coaxial_example


def run_geometry(run, bin_dir, cache, version, *, geometry, ideal_grids=(), sources=None,
                 placed_steps=None, measurements=None, sample_atol_m=None, input_model=None, space_bytes=None):
    action = "prepare" if input_model is None else "read"
    projected = projection(geometry, ideal_grids=ideal_grids, sources=sources,
                           placed_steps=placed_steps, measurements=measurements, sample_atol_m=sample_atol_m)
    digest = run.fingerprint(input_model) if input_model is not None else None
    bytecode = compiled_class(run, bin_dir, cache, version, "GeometryRun")
    key = batch_key(bin_dir, bytecode, version, f"geometry-{action}",
                    projected[0], input_identity=digest)

    def prepare(work):
        return geometry_run(bin_dir, bytecode, work, projected,
                            input_model=input_model, input_identity=digest,
                            fingerprint_model=run.fingerprint).argv

    summary = {}
    def validate(work):
        summary.update(geometry_result(work, projected, reopened=input_model is not None))

    if input_model is not None:
        space_bytes = max(space_bytes or 0, Path(input_model).stat().st_size)
    result = run.native(action, key, prepare, validate=validate, space={run.root: space_bytes})
    if not summary:
        validate(result)
    return result, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("version")
    parser.add_argument("--input-model", type=Path)
    parser.add_argument("--space-bytes", type=int)
    args = parser.parse_args()
    if not (args.batch / "index.sqlite").is_file():
        parser.error("Provide the existing batch root.")
    instrument = coaxial_example()
    result, summary = run_geometry(Run(args.batch), args.bin, args.cache, args.version,
                                   geometry=instrument.layout.electrode_geometry,
                                   ideal_grids=instrument.ideal_grids, input_model=args.input_model,
                                   space_bytes=args.space_bytes)
    print(json.dumps({"directory": str(result), **summary}))
