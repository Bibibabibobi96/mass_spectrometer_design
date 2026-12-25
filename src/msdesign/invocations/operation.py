"""One external operation. No process management, storage or software imports."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

KINDS = frozenset(("prepare", "compile", "read", "solve", "fly"))


class InputFiles(Protocol):
    """The only input operations a request builder may use."""
    def identify(self, file: str | Path) -> str: ...
    def production(self, file: str | Path, identity: str) -> str | None:
        """Opaque common origin of confirmed managed files, or None for other inputs."""
        ...
    def stage_copy(self, source: str | Path, target: Path, *, expected: str | None = None) -> None: ...


@dataclass(frozen=True)
class Evidence:
    """Observed completion and metered starts. None means the count is unresolved."""
    complete: bool
    meter: str | None = None
    starts: int | None = 0
    saved: tuple[str, ...] = ()

    def __post_init__(self):
        if isinstance(self.saved, str):
            raise TypeError("List separately saved originals by file")
        object.__setattr__(self, "saved", tuple(self.saved))
        if (type(self.complete) is not bool or self.meter not in (None, "fly", "solve")
                or self.starts is not None and (type(self.starts) is not int or self.starts < 0)
                or self.meter is None and self.starts != 0):
            raise ValueError("Invalid native action receipt")


@dataclass(frozen=True)
class Files:
    """Required files, working copies and (output, optional member, supporting files)."""
    products: tuple[str, ...]
    copies: tuple[str, ...] = ()
    outputs: tuple[tuple[str, str | None, tuple[str, ...]], ...] = ()

    def __post_init__(self):
        if isinstance(self.products, str) or isinstance(self.copies, str):
            raise TypeError("List artifacts and working copies individually")
        object.__setattr__(self, "products", tuple(self.products))
        object.__setattr__(self, "copies", tuple(self.copies))
        object.__setattr__(self, "outputs", tuple((k, m, tuple(files)) for k, m, files in self.outputs))


@dataclass(frozen=True, slots=True)
class Growth:
    """One concurrent contribution on a destination. Unknown peaks require an explicit basis or allowance."""
    name: str
    peak: int | None
    basis: str = "known"
    final: int | None = None
    retained: int | None = None

    def __post_init__(self):
        if (not self.name or self.basis not in {"known", "bounded", "estimated", "unknown"}
                or (self.peak is None) != (self.basis == "unknown")):
            raise ValueError("Specify growth and its basis")
        previous = self.peak
        for key in ("peak", "final", "retained"):
            value = getattr(self, key)
            if value is None:
                object.__setattr__(self, key, previous)
            elif type(value) is not int or value < 0 or previous is not None and value > previous:
                raise ValueError("Expected nonnegative peak >= final >= retained")
            else:
                previous = value


@dataclass(frozen=True, kw_only=True)
class Operation:
    """The adapter supplies one action and its matching evidence and output readers."""
    method: str
    kind: str
    key: str
    prepare: Callable[[Path], Sequence[str | Path]]
    observe: Callable[[Path, int | None], Evidence]
    collect: Callable[[Path], Files]
    exclusive: tuple[str, ...]
    check_inputs: Callable[[], None]
    growth: tuple[Growth, ...] = ()
    scale: str = ""
    allowance: int | None = None
    cores: int = 1
    inputs: tuple[tuple[str, str | tuple[int, ...] | None], ...] = ()
    read_only: tuple[Path, ...] = ()
    coverage: tuple[str, Callable[[Path], bool]] | None = None

    def __post_init__(self):
        object.__setattr__(self, "growth", tuple(self.growth))
        if (type(self.cores) is not int or self.cores < 1 or self.kind not in KINDS or not isinstance(self.scale, str)
                or any(not isinstance(s, str) or not s.strip() for s in (self.method, self.key))
                or self.allowance is not None and (type(self.allowance) is not int or self.allowance <= 0)
                or self.exclusive and not self.growth or any(type(g) is not Growth for g in self.growth)
                or not all(map(callable, (self.prepare, self.observe, self.collect, self.check_inputs)))):
            raise ValueError("Bind native action, method, inputs, command, receipt and artifacts")
        names = tuple(self.exclusive)
        if isinstance(self.exclusive, str) or any(type(name) is not str or not name.strip() for name in names):
            raise ValueError("List mutually exclusive programs individually")
        object.__setattr__(self, "exclusive", names)
        object.__setattr__(self, "inputs", tuple(dict.fromkeys(self.inputs)))
        object.__setattr__(self, "read_only", tuple(dict.fromkeys(map(Path, self.read_only))))
        if not set(self.read_only) <= {Path(p) for p, v in self.inputs if v is not None}:
            raise ValueError("Read-only paths must be bound inputs")
        if self.coverage is not None:
            base, covers = self.coverage
            if not base or not self.key.startswith(base + ":") or not callable(covers):
                raise ValueError("Bind a recording variant to its exact motion and coverage check")

    @property
    def program(self):
        """The method namespace is the resource and license family."""
        return self.method.partition(".")[0]


@dataclass(frozen=True, slots=True)
class Submission:
    """A request channel for one purpose. The issuer enforces the permitted sequence."""
    kind: str
    inputs: InputFiles
    send: Callable[[Operation], Path]
    cores: int | None = None
