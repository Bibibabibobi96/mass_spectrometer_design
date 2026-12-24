"""Named selections, explicit adjustment ranges and immutable resource references."""
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..physics.quantities import real64


@dataclass(frozen=True)
class Adjustment:
    target: tuple[str, ...]
    lower: float = field(metadata={"unit": lambda x: x.unit})
    upper: float = field(metadata={"unit": lambda x: x.unit})
    unit: str

    def __post_init__(self):
        object.__setattr__(self, "target", tuple(self.target))
        if not self.target or not all(self.target) or not self.unit or real64(self.lower) >= real64(self.upper):
            raise ValueError("Specify a target, unit and ordered adjustment interval")


@dataclass(frozen=True)
class Resource:
    """A portable, pinned external object. Never a path to auto-load."""
    name: str
    revision: str
    size: int
    sha256: str

    def __post_init__(self):
        if (not self.name or not self.revision.strip() or type(self.size) is not int or self.size < 0
                or len(self.sha256) != 64 or set(self.sha256) - set("0123456789abcdef")):
            raise ValueError("Expected a named resource with revision, size and digest")


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class Contents:
    """Independent, explicitly named items. No implicit inclusion of related work."""
    items: Mapping[str, object]

    def __post_init__(self):
        if not self.items or any(type(k) is not str or not k.strip() for k in self.items):
            raise ValueError("Specify named model contents")
        object.__setattr__(self, "items", _freeze(self.items))

    def select(self, *names):
        if len(set(names)) != len(names):
            raise ValueError("Select distinct items")
        return Contents({k: self.items[k] for k in names})

    def updated(self, **items):
        return Contents(dict(self.items) | items)
