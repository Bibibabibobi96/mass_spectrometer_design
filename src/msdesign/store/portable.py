"""Pure filename and JSON rules shared by model deliveries and research archives."""
import json
from pathlib import PureWindowsPath


def member_path(name):
    parts = name.split("/")
    if any(not p or p in (".", "..") or p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
           or any(c in '<>:"\\|?*' or ord(c) < 32 for c in p) for p in parts):
        raise ValueError("Unsafe delivery member")
    return name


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
