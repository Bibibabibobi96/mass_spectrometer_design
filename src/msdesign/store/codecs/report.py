"""One portable numerical report. Read only selected quantities, never Python objects."""
from collections.abc import Mapping
from pathlib import Path
import json

import h5py
import numpy as np


def write_report(path, result):
    with h5py.File(path, "x") as data:
        def encode(value):
            if isinstance(value, np.ndarray):
                if value.dtype.kind == "O":
                    if not all(isinstance(s, str) for s in value.flat):
                        return encode(value.tolist())
                    value = value.astype(str)
                if value.dtype.kind == "U":
                    value = np.char.encode(value, "utf-8")
                key = "a" + str(len(data))
                data.create_dataset(key, data=value, chunks=True if value.ndim and value.size else None)
                return {"$array": key}
            if isinstance(value, Mapping):
                return {str(k): encode(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [encode(v) for v in value]
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, np.generic):
                return value.item()
            return value
        meta = json.dumps(encode(result), ensure_ascii=False, allow_nan=False)
        data.create_dataset("report", data=meta.encode("utf-8"))
        data.attrs["format"] = "msdesign-report/1"


def read_report(path, only=None):
    with h5py.File(path, "r") as data:
        if data.attrs.get("format") != "msdesign-report/1":
            raise ValueError("Unsupported numerical report")
        def dataset(key):
            if "/" in key or not isinstance(data.get(key, getlink=True), h5py.HardLink):
                raise ValueError("Missing local report array")
            item = data[key]
            if not isinstance(item, h5py.Dataset) or item.is_virtual or item.external:
                raise ValueError("A report must be self-contained")
            if key != "report" and item.dtype.kind == "S":
                return np.char.decode(item[()], "utf-8")
            return item[()]
        def decode(value):
            if isinstance(value, dict):
                if set(value) == {"$array"}:
                    return dataset(value["$array"])
                return {k: decode(v) for k, v in value.items()}
            if isinstance(value, list):
                return [decode(v) for v in value]
            return value
        meta = json.loads(dataset("report"))
        return {k: decode(v) for k, v in meta.items() if only is None or k in only}
