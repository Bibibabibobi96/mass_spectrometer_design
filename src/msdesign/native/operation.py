"""One external operation. No process management, storage or software imports."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Evidence:
    """Observed completion and metered starts. None means the count is unresolved."""
    complete: bool
    meter: str | None = None
    starts: int | None = 0

    def __post_init__(self):
        if (type(self.complete) is not bool or self.meter not in (None, "fly", "solve")
                or self.starts is not None and (type(self.starts) is not int or self.starts < 0)
                or self.meter is None and self.starts != 0):
            raise ValueError("无效的原生动作凭据")


@dataclass(frozen=True)
class Files:
    """Names relative to one attempt. A required copy remains protected."""
    products: tuple[str, ...]
    copies: tuple[str, ...] = ()

    def __post_init__(self):
        if isinstance(self.products, str) or isinstance(self.copies, str):
            raise TypeError("请逐项列出产物和工作副本")
        object.__setattr__(self, "products", tuple(self.products))
        object.__setattr__(self, "copies", tuple(self.copies))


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
    peak_bytes: int = 0

    def __post_init__(self):
        if (self.kind not in ("prepare", "compile", "read", "solve", "fly")
                or any(not isinstance(s, str) or not s.strip() for s in (self.method, self.key))
                or type(self.peak_bytes) is not int or self.peak_bytes < 0
                or not all(map(callable, (self.prepare, self.observe, self.collect)))):
            raise ValueError("原生请求须绑定动作、方法、输入、命令、凭据和产物")
        if isinstance(self.exclusive, str) or any(not name for name in self.exclusive):
            raise ValueError("须逐项列出互斥程序")
        object.__setattr__(self, "exclusive", tuple(self.exclusive))
