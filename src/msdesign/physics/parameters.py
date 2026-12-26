"""Independent scientific inputs, immutable edits and comparisons without file or GUI state."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from functools import cache
from types import MappingProxyType, UnionType
from typing import get_args, get_origin, get_type_hints, Literal

import numpy as np


@cache
def input_types(cls):
    hints = get_type_hints(cls)
    return MappingProxyType({f.name: hints[f.name] for f in fields(cls) if f.init})


def _matches(x, hint):
    if isinstance(x, np.generic):
        x = x.item()
    kind, args = get_origin(hint), get_args(hint)
    if kind is UnionType:
        return any(_matches(x, t) for t in args)
    if kind is Literal:
        return any(type(x) is type(a) and x == a for a in args)
    if kind is tuple:
        return type(x) is tuple and (
            all(_matches(v, args[0]) for v in x) if args[-1] is ... else
            len(x) == len(args) and all(_matches(v, t) for v, t in zip(x, args)))
    if kind is Mapping:
        return isinstance(x, Mapping) and all(_matches(k, args[0]) and _matches(v, args[1])
                                              for k, v in x.items())
    return hint is object or type(x) is hint or hint is float and type(x) is int


def check_input(name, value, hint):
    if not _matches(value, hint):
        raise ValueError(f"Invalid input for {name}")


def _inactive(model):
    """A design may keep dormant construction inputs for undo and model exchange."""
    return model.inactive_inputs() if hasattr(model, "inactive_inputs") else ()


def updated_inputs(model, changes):
    """Apply one explicit tree of field and tuple edits. Rebuild changed parents only."""
    if not isinstance(changes, dict):
        raise TypeError("Specify edits by field or tuple index")
    if not changes:
        return model
    if isinstance(model, (tuple, list)):
        # Saved project vectors can arrive as JSON arrays. Rebuild immutable inputs.
        items = list(model)
        for i, patch in changes.items():
            if type(i) is not int or not 0 <= i < len(items):
                raise ValueError("Invalid input index")
            items[i] = updated_inputs(items[i], patch) if isinstance(patch, dict) else patch
        return tuple(items)
    if not is_dataclass(type(model)):
        raise ValueError("Select a field or tuple before editing nested inputs")
    hints = input_types(type(model))
    if not changes.keys() <= hints.keys():
        raise ValueError("Only independent inputs can be edited")
    values = {}
    for k, patch in changes.items():
        values[k] = updated_inputs(getattr(model, k), patch) if isinstance(patch, dict) else patch
        check_input(k, values[k], hints[k])
    updated = replace(model, **values)
    # A structure change may clear a dimension that belonged only to the old shape.
    inactive = values.keys() & _inactive(updated)
    if inactive:
        inactive -= {k for k in inactive if values[k] is None and k not in _inactive(model)}
    if inactive:
        raise ValueError(f"Inactive inputs for this design: {', '.join(sorted(inactive))}")
    return updated


_UNITS = {"m_s": "m/s", "m2": "m²", "s": "s", "m": "m", "v": "V", "rad": "rad", "k": "K",
          "hz": "Hz", "j": "J", "kg": "kg", "c": "C"}


def parameters(model):
    """Editable inputs only. Metadata lives with the field, never in the GUI or the file."""
    inactive = _inactive(model)
    for f in fields(model):
        if f.init and f.name not in inactive:
            unit = next((v for k, v in _UNITS.items() if f.name.endswith("_"+k)), None)
            info = {"unit": unit, "label": f.name.replace("_", " ").capitalize(),
                    "annotation": input_types(type(model))[f.name], **f.metadata}
            if callable(info["unit"]):
                info["unit"] = info["unit"](model)
            if "axis_keys" in info:
                info["axis_names"] = lambda _, keys=info.pop("axis_keys"), owner=model: keys(owner)
            if get_origin(info["annotation"]) is Literal:
                info["choices"] = get_args(info["annotation"])
            # Fixed dimensions can be edited independently. A variable tuple may
            # change shape, for example between a diameter and two edge lengths.
            if "axis_names" in info and all(t is float for t in get_args(info["annotation"])):
                info["display_axes"] = tuple(info["axis_names"](getattr(model, f.name)))
            info.setdefault("display_unit", {"m": "mm", "s": "µs", "rad": "deg"}.get(info["unit"], info["unit"]))
            yield f.name, getattr(model, f.name), info
