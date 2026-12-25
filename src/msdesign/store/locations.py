"""Explicit data locations. A root marker identifies a scope, never a grant."""
from dataclasses import dataclass
import json
from pathlib import Path
from uuid import UUID, uuid4

from .index import has_index, transaction


_MARKER = "msdesign-root.json"
_AREAS = {"designs", "conditions", "instruments", "experiments", "simulations", "studies",
          "deliveries", "archives", "quarantine"}


def _component(name):
    if not name or Path(name).name != name or name == ".." or ":" in name or "\\" in name:
        raise ValueError("Expected one local filename")
    return name


@dataclass(frozen=True, slots=True)
class DataRoot:
    id: str
    path: Path

    @classmethod
    def create(cls, path):
        path = Path(path).resolve()
        if any((p / ".git").exists() or (p / _MARKER).exists() for p in (path, *path.parents)):
            raise ValueError("Use a new data root outside repositories and other data roots")
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise ValueError("Select an empty directory")
        with (path / _MARKER).open("x", encoding="ascii") as file:
            json.dump({"format": 1, "id": uuid4().hex}, file)
        return cls.open(path)

    @classmethod
    def open(cls, path):
        path = Path(path).resolve(strict=True)
        marker = path / _MARKER
        if marker.is_symlink():
            raise ValueError("Linked root marker")
        info = json.loads(marker.read_text(encoding="ascii"))
        if (not isinstance(info, dict) or info.get("format") != 1 or not isinstance(info.get("id"), str)
                or UUID(hex=info["id"]).hex != info["id"]):
            raise ValueError("Invalid data root")
        return cls(info["id"], path)

    @property
    def status(self):
        try:
            return "verified" if self == self.open(self.path) else "conflict"
        except FileNotFoundError:
            return "missing" if self.path.is_dir() else "offline"
        except OSError:
            return "unverified"
        except (KeyError, TypeError, ValueError):
            return "conflict"

    def location(self, area, name):
        """Return only a verified, explicitly selected location. Never create it here."""
        if area not in _AREAS or self.status != "verified":
            raise ValueError("Unknown area or unverified root")
        path = self.path / area / _component(name)
        if path.resolve() != path:
            raise ValueError("Linked location")
        return path

    def new_study(self, name):
        """Create a fresh, empty authority, including after loss of the original workstation."""
        root = self.location("studies", name)
        root.mkdir(parents=True, exist_ok=False)
        with transaction(root, create=True):
            return root


def directory(root, ident, *, published, historical=False):
    root = Path(root)
    _component(ident)
    if historical:
        return root / (ident if published else "tmp-" + ident)
    return root / ("results" if published else "work") / ident


def batch_of(work):
    """Identify the owner of an actual trial path, including the original flat layout."""
    parent = Path(work).parent
    if parent.name in ("results", "work") and has_index(parent.parent):
        return parent.parent
    return parent
