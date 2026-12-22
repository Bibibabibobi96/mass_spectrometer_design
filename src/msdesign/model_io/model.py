"""Small editable scientific documents. Decode only a closed vocabulary of constructor inputs."""
from collections.abc import Mapping
from dataclasses import fields
from functools import cache
from math import isfinite
from types import MappingProxyType, UnionType
from typing import get_args, get_origin, get_type_hints, Literal

import numpy as np

from ..store.codecs.parameters import read_parameters, write_parameters
from .definitions import Alignment, Assembly, Contents, Location, NAMES, TYPES


_FORMAT = "msdesign/1"
_V2_FIELD = {Assembly: "platform", Alignment: "opposed"}
_DTYPES = {"float64", "int64", "bool"}


@cache
def _inputs(cls):
    hints = get_type_hints(cls)
    return {f.name: hints[f.name] for f in fields(cls) if f.init}


def _matches(x, hint):
    kind, args = get_origin(hint), get_args(hint)
    if kind is UnionType:
        return any(_matches(x, t) for t in args)
    if kind is Literal:
        return x in args
    if kind is tuple:
        return type(x) is tuple and (
            all(_matches(v, args[0]) for v in x) if args[-1] is ... else
            len(x) == len(args) and all(_matches(v, t) for v, t in zip(x, args)))
    if kind is Mapping:
        return isinstance(x, Mapping) and all(_matches(k, args[0]) and _matches(v, args[1])
                                              for k, v in x.items())
    return hint is object or type(x) is hint or hint is float and type(x) is int


def _scalar(v):
    if v is None or type(v) in (str, bool, int) or type(v) is float and isfinite(v):
        return v
    raise ValueError(f"Unsupported or nonfinite model value of type {type(v).__name__}")


def document(model):
    """Inline unique values. Only identity sharing produces an extra definition."""
    definitions, seen = {}, {}

    def encode(v):
        if type(v) in NAMES:
            if id(v) in seen:
                first = seen[id(v)]
                if "ref" not in first:
                    key = f"d{len(definitions)+1}"
                    definitions[key] = first.copy()
                    first.clear()
                    first["ref"] = key
                return first.copy()
            node = {"type": NAMES[type(v)], "version": 2 if type(v) in _V2_FIELD else 1}
            seen[id(v)] = node
            node["data"] = {k: NAMES[v.expected] if type(v) is Location and k == "expected"
                            else encode(getattr(v, k)) for k in _inputs(type(v))}
            return node
        if isinstance(v, Mapping):
            return {"pairs": [[encode(k), encode(x)] for k, x in v.items()]}
        if isinstance(v, tuple):
            return [encode(x) for x in v]
        if isinstance(v, np.ndarray):
            if (v.dtype.name not in _DTYPES or v.ndim == 0 or not v.size or
                    not np.isfinite(v).all()):
                raise ValueError("Expected a finite nonempty scientific array")
            return {"array": v.dtype.name, "values": v.tolist()}
        return _scalar(v.item() if isinstance(v, np.generic) else v)

    if type(model) not in NAMES:
        raise TypeError("Select a supported scientific object or named contents")
    definitions["model"] = encode(model)
    return {"format": _FORMAT, "root": "model", "definitions": definitions}


def _definitions(record):
    if (set(record) != {"format", "root", "definitions"} or record["format"] != _FORMAT
            or type(record["root"]) is not str or type(record["definitions"]) is not dict
            or record["root"] not in record["definitions"]):
        raise ValueError("Invalid or unsupported model format or root")
    return record["definitions"]


def restore(record, *, only=None):
    definitions = _definitions(record)
    done, active = {}, set()

    def resolve(key):
        if type(key) is not str or key not in definitions or key in active:
            raise ValueError("Missing or circular definition")
        if key not in done:
            active.add(key)
            node = definitions[key]
            if type(node) is not dict or "type" not in node:
                raise ValueError("Expected a scientific definition")
            if only is not None and key == record["root"]:
                if node["type"] != NAMES[Contents] or type(only) not in (tuple, list):
                    raise ValueError("Select named items from Contents")
                data = node["data"]
                pairs = data["items"]["pairs"]
                names = {k for k, _ in pairs}
                if len(names) != len(pairs) or not set(only) <= names:
                    raise ValueError("Missing or repeated item")
                node = dict(node, data=dict(data, items={"pairs": [p for p in pairs if p[0] in only]}))
            done[key] = decode(node)
            active.remove(key)
        return done[key]

    def decode(v):
        if type(v) is list:
            return tuple(map(decode, v))
        if type(v) is not dict:
            return _scalar(v)
        if v.keys() == {"ref"}:
            return resolve(v["ref"])
        if v.keys() == {"pairs"}:
            pairs = v["pairs"]
            if type(pairs) is not list or any(type(p) is not list or len(p) != 2 for p in pairs):
                raise ValueError("Invalid named values")
            items = {decode(k): decode(x) for k, x in pairs}
            if len(items) != len(pairs):
                raise ValueError("Repeated key in model")
            return MappingProxyType(items)
        if v.keys() == {"array", "values"} and v["array"] in _DTYPES:
            data = np.asarray(v["values"])
            if (not data.ndim or not data.size or data.dtype.name != v["array"]
                    or not np.isfinite(data).all()):
                raise ValueError("Invalid numeric array")
            data.flags.writeable = False
            return data
        if (v.keys() != {"type", "version", "data"} or v["type"] not in TYPES
                or type(v["version"]) is not int or
                (v["version"] != 1 and (v["version"] != 2 or TYPES[v["type"]] not in _V2_FIELD))):
            raise ValueError("Unknown model type or version")
        cls = TYPES[v["type"]]
        hints = _inputs(cls)
        if cls in _V2_FIELD and v["version"] == 1:
            hints = {k: t for k, t in hints.items() if k != _V2_FIELD[cls]}
        if type(v["data"]) is not dict or v["data"].keys() != hints.keys():
            raise ValueError(f"Unexpected or missing inputs for {v['type']}")
        args = {k: decode(x) for k, x in v["data"].items()}
        if cls is Location:
            args["expected"] = TYPES.get(args["expected"])
        for k, x in args.items():
            if not _matches(x, hints[k]):
                raise ValueError(f"Invalid input for {v['type']}.{k}")
        return cls(**args)

    model = resolve(record["root"])
    if only is None and done.keys() != definitions.keys():
        raise ValueError("Unreachable definitions in model")
    return model


def save_model(path, model):
    record = document(model)
    restore(record)
    write_parameters(path, record)


def open_model(path, *, only=None):
    return restore(read_parameters(path), only=only)


def inspect_model(path):
    """Return declared names and versions, even for an unknown scientific type."""
    record = read_parameters(path)
    return record["root"], {k: (v["type"], v["version"]) for k, v in _definitions(record).items()}


def item_types(record):
    """Names and declared types, without constructing other items or resolving attachments."""
    definitions = _definitions(record)
    root = definitions[record["root"]]
    if root["type"] != NAMES[Contents]:
        return {None: root["type"]}
    pairs = root["data"]["items"]["pairs"]
    result = {}
    for k, node in pairs:
        if type(k) is not str or k in result:
            raise ValueError("Invalid or repeated item")
        if isinstance(node, dict) and "ref" in node:
            node = definitions[node["ref"]]
        result[k] = node.get("type") if isinstance(node, dict) else None
    return result


_UNITS = {"m_s": "m/s", "m2": "m²", "s": "s", "m": "m", "v": "V", "rad": "rad", "k": "K",
          "hz": "Hz", "j": "J", "kg": "kg", "c": "C"}


def parameters(model):
    """Editable inputs only. Metadata lives with the field, never in the GUI or the file."""
    for f in fields(model):
        if f.init:
            unit = next((v for k, v in _UNITS.items() if f.name.endswith("_"+k)), None)
            info = {"unit": unit, "label": f.name.replace("_", " ").capitalize(),
                    "annotation": _inputs(type(model))[f.name], **f.metadata}
            info.setdefault("display_unit", {"m": "mm", "s": "µs", "rad": "deg"}.get(info["unit"], info["unit"]))
            yield f.name, getattr(model, f.name), info


def differences(left, right, path=()):
    """Yield paths of unequal independent inputs, ignoring file and definition names."""
    if type(left) is type(right) and type(left) in NAMES:
        if type(left) is Assembly:
            for a, b in zip(left.mounts, right.mounts):
                if a.name == b.name and tuple(left.uses(a.part)) != tuple(right.uses(b.part)):
                    yield path+("shared_design", a.name)
        for k in _inputs(type(left)):
            yield from differences(getattr(left, k), getattr(right, k), path+(k,))
    elif isinstance(left, Mapping) and isinstance(right, Mapping) and left.keys() == right.keys():
        for k in left:
            yield from differences(left[k], right[k], path+(k,))
    elif type(left) is type(right) is tuple and len(left) == len(right):
        for i, (a, b) in enumerate(zip(left, right)):
            yield from differences(a, b, path+(i,))
    elif type(left) is not type(right) or isinstance(left, (tuple, Mapping)) or not np.array_equal(left, right):
        yield path
