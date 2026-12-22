"""Read and write one small, self-contained parameter record without a batch."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def write_parameters(path, values):
    if not isinstance(values, dict):
        raise ValueError("Parameter record requires named fields")
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "record.json"
        staged.write_text(json.dumps(values, allow_nan=False, indent=2), encoding="utf-8")
        staged.replace(path)


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Repeated parameter name")
    return values


def parse_parameters(text):
    values = json.loads(text, object_pairs_hook=_unique)
    if not isinstance(values, dict):
        raise ValueError("Parameter record requires named fields")
    return values


def read_parameters(path):
    return parse_parameters(Path(path).read_text(encoding="utf-8"))
