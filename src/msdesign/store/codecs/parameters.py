"""Read and write one small, self-contained parameter record without a batch."""
import json
from pathlib import Path


def write_parameters(path, values):
    if not isinstance(values, dict):
        raise ValueError("Parameter record requires named fields")
    Path(path).write_text(json.dumps(values, allow_nan=False, indent=2), encoding="utf-8")


def read_parameters(path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Parameter record requires named fields")
    return values
