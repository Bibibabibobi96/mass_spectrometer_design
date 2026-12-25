"""Read and write one small, self-contained parameter record without a batch."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..portable import parse_parameters


def write_parameters(path, values):
    if not isinstance(values, dict):
        raise ValueError("Parameter record requires named fields")
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "record.json"
        staged.write_text(json.dumps(values, allow_nan=False, indent=2), encoding="utf-8")
        staged.replace(path)


def read_parameters(path):
    return parse_parameters(Path(path).read_text(encoding="utf-8"))
