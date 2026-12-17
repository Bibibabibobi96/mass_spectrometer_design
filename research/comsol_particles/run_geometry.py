"""Build or cold-reopen the demonstration layout geometry without a solver."""

import argparse
import json
from pathlib import Path

from msdesign.adapters.comsol.geometry import run_geometry
from msdesign.execution import Run
from msdesign.store.index import has_index
from msdesign.assemblies.orthogonal_accelerator__single_reflection_tof import coaxial_example


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("bin", type=Path)
    parser.add_argument("version")
    parser.add_argument("--input-model", type=Path)
    parser.add_argument("--space-bytes", type=int)
    args = parser.parse_args()
    if not has_index(args.batch):
        parser.error("Provide the existing batch root.")
    instrument = coaxial_example()
    kind = "read" if args.input_model is not None else "prepare"
    scope = Run(args.batch).scope(kind, compile_first=True)
    result, summary = run_geometry(scope, args.bin, args.version,
                                   geometry=instrument.layout.electrode_geometry,
                                   ideal_grids=instrument.ideal_grids, input_model=args.input_model,
                                   space_bytes=args.space_bytes)
    print(json.dumps({"directory": str(result), **summary}))
