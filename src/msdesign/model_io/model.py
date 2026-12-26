"""Editable documents. Only explicitly supported scientific inputs can be constructed."""
from collections.abc import Mapping
from math import isfinite
from types import MappingProxyType

import numpy as np

from ..physics.parameters import check_input, input_types
from ..store.codecs.parameters import read_parameters, write_parameters
from .types import model_type, type_name


_FORMAT = "msdesign/1"
_V2_FIELD = {"assembly": "platform", "alignment": "opposed"}
_VERSIONS = {"assembly": 2, "alignment": 2, "gun_setup": 2, "primary_study": 2,
             "rectilinear_processor": 4, "processor_extraction": 2, "stripe_corrector": 2,
             "stripe_cut": 3, "right_angle_prism": 3, "shielded_accelerator": 4, "gridded_mirror": 3,
             "mirror_plate": 2, "round_lens": 2, "parallel_plates": 2, "electric_sector": 2,
             "helical_filament": 2, "apertured_tube": 2, "planar_collector": 2, "measurement_section": 2,
             "anode": 2, "wehnelt_optics": 2, "crossed_cell": 3, "equipotential": 2}
_DTYPES = {"float64", "int64", "bool"}


def _scalar(v):
    if v is None or type(v) in (str, bool, int) or type(v) is float and isfinite(v):
        return v
    raise ValueError(f"Unsupported or nonfinite model value of type {type(v).__name__}")


def document(model):
    """Inline unique values. Only identity sharing produces an extra definition."""
    definitions, seen = {}, {}

    def encode(v):
        if (tag := type_name(type(v))) is not None:
            if id(v) in seen:
                first = seen[id(v)]
                if "ref" not in first:
                    key = f"d{len(definitions)+1}"
                    definitions[key] = first.copy()
                    first.clear()
                    first["ref"] = key
                return first.copy()
            node = {"type": tag, "version": _VERSIONS.get(tag, 1)}
            seen[id(v)] = node
            data = node["data"] = {}
            for key, hint in input_types(type(v)).items():
                value = getattr(v, key)
                check_input(f"{tag}.{key}", value, hint)
                data[key] = type_name(value) if hint is type else encode(value)
                if hint is type and data[key] is None:
                    raise ValueError("Unsupported model reference type")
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

    if type_name(type(model)) is None:
        raise TypeError("Select a supported scientific object or named contents")
    definitions["model"] = encode(model)
    return {"format": _FORMAT, "root": "model", "definitions": definitions}


def _definitions(record):
    if (type(record) is not dict or set(record) != {"format", "root", "definitions"} or record["format"] != _FORMAT
            or type(record["root"]) is not str or type(record["definitions"]) is not dict
            or record["root"] not in record["definitions"]):
        raise ValueError("Invalid or unsupported model format or root")
    definitions = record["definitions"]
    if any(type(v) is not dict or type(v.get("type")) is not str or type(v.get("version")) is not int
           for v in definitions.values()):
        raise ValueError("Invalid model definition")
    return definitions


def _items(node):
    """Validate the selection envelope only. Unselected values are opaque."""
    try:
        items = node["data"]["items"]
        if type(items) is not dict or items.keys() != {"pairs"}:
            raise ValueError("Invalid named items")
        pairs = items["pairs"]
    except (KeyError, TypeError) as error:
        raise ValueError("Missing named items") from error
    if type(pairs) is not list or not pairs or any(
            type(p) is not list or len(p) != 2 or type(p[0]) is not str or not p[0].strip() for p in pairs):
        raise ValueError("Invalid named items")
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("Repeated item")
    return pairs


def restore(record, *, only=None):
    definitions = _definitions(record)
    done, active = {}, set()

    def resolve(key):
        if type(key) is not str or key not in definitions or key in active:
            raise ValueError("Missing or circular definition")
        if key not in done:
            active.add(key)
            node = definitions[key]
            if only is not None and key == record["root"]:
                if node["type"] != "contents" or type(only) not in (tuple, list):
                    raise ValueError("Select named items from Contents")
                pairs = _items(node)
                selected = [p for p in pairs if p[0] in only]
                if not only or len(selected) != len(only):
                    raise ValueError("Missing or repeated item")
                node = dict(node, data=dict(node["data"], items={"pairs": selected}))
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
        if (v.keys() != {"type", "version", "data"} or type(v["type"]) is not str
                or type(v["version"]) is not int):
            raise ValueError("Unknown model type or version")
        tag = v["type"]
        legacy = v["version"] == 1 and tag in _V2_FIELD
        if not legacy and v["version"] != _VERSIONS.get(tag, 1):
            raise ValueError(f"Unknown model type or version for {tag} (v{v['version']})")
        cls = model_type(tag)
        hints = input_types(cls)
        if legacy:
            hints = {k: t for k, t in hints.items() if k != _V2_FIELD[tag]}
        if type(v["data"]) is not dict or v["data"].keys() != hints.keys():
            raise ValueError(f"Unexpected or missing inputs for {tag}")
        args = {}
        for k, x in v["data"].items():
            args[k] = model_type(x) if hints[k] is type and type(x) is str else decode(x)
            check_input(f"{tag}.{k}", args[k], hints[k])
        return cls(**args)

    model = resolve(record["root"])
    if only is None and done.keys() != definitions.keys():
        raise ValueError("Unreachable definitions in model")
    return model


def save_model(path, model):
    write_parameters(path, document(model))


def open_model(path, *, only=None):
    return restore(read_parameters(path), only=only)


class ModelDirectory:
    """Declared structure of a single snapshot. No type resolution or attachment reads."""

    def __init__(self, record, attachments):
        definitions = _definitions(record)
        self._record = record
        self.format, self.root = record["format"], record["root"]
        self.attachments = attachments
        self.definitions = MappingProxyType({k: (v["type"], v["version"]) for k, v in definitions.items()})
        root = definitions[self.root]
        pairs = _items(root) if root["type"] == "contents" else [(None, root)]
        items, references = {}, {}
        for key, node in pairs:
            if isinstance(node, dict) and node.keys() == {"ref"} and type(node["ref"]) is str:
                references[key] = node["ref"]
                node = definitions.get(node["ref"])
            items[key] = (node.get("type"), node.get("version")) if isinstance(node, dict) else (None, None)
        self.items = MappingProxyType(items)
        self.references = MappingProxyType(references)

    def read(self, only=None):
        """Restore only the selection and its transitive dependencies from this snapshot."""
        return restore(self._record, only=only)
