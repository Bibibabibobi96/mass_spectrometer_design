"""These local tools share the research workstation. An existing job takes priority."""

import shutil
import stat
from pathlib import Path

EXCLUSIVE_PROCESSES = ("simion", "comsol")


def file_stamp(path):
    """Short-lived evidence for a file referenced directly by a native tool, never a reuse key."""
    info = path.stat(follow_symlinks=False)
    if not info.st_size or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Empty or replaced native input {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def desktop_copy(source, destination):
    """Create an independent editable file. Never link to or overwrite a managed asset."""
    stamp = file_stamp(source)
    with source.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if file_stamp(source) != stamp or destination.stat().st_size != stamp[2]:
        raise ValueError(f"File changed during delivery {source.name}")
    return destination


class BoundFiles:
    """Keep the exact file set stable from identification through native consumption."""

    def __init__(self, identify):
        self._identify = identify
        self._stamps = {}
        self._ids = {}

    def watch(self, path):
        path = Path(path).absolute()
        current = file_stamp(path) if path.exists() else None
        if self._stamps.setdefault(path, current) != current:
            raise ValueError(f"Bound native input changed {path}")
        return current

    def identify(self, path):
        path = Path(path).absolute()
        if self.watch(path) is None:
            raise FileNotFoundError(path)
        if path not in self._ids:
            self._ids[path] = self._identify(path)
        return self._ids[path]

    def check(self):
        for path in self._stamps:
            self.watch(path)

    @property
    def identities(self):
        """Keep stamp-only inputs (e.g. electrode labels) and observed absences without reading them."""
        return tuple((str(path), self._ids.get(path, tuple(stamp) if stamp else None))
                     for path, stamp in self._stamps.items())
