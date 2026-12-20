"""One physical problem. Numerical handoffs take place inside overlapping trusted domains."""

from dataclasses import dataclass
from functools import cached_property

from ..geometry.extent import Extent
from ..geometry.placement import Placement
from ..geometry.shapes import box_faces, inside_faces
from ..physics.quantities import vector


@dataclass(frozen=True)
class FieldWindow:
    problem: str
    source: str
    computed: Extent
    reliable: Extent
    active: Extent
    spacing_m: tuple[float, float, float]

    def __post_init__(self):
        h = vector(self.spacing_m, 3)
        if min(h) <= 0 or any(type(s) is not str or not s.strip() for s in (self.problem, self.source)):
            raise ValueError("Specify problem revision, field source and positive step")
        if (not self.computed.encloses(self.reliable) or not self.reliable.encloses(self.active)):
            raise ValueError("Active extent must lie within trusted extent inside computed domain")
        object.__setattr__(self, "spacing_m", h)

    @cached_property
    def active_faces(self):
        axes = tuple(zip(self.active.low_m, self.active.high_m))
        return tuple(box_faces(axes, Placement(), self.source))


@dataclass(frozen=True)
class Coverage:
    domain: Extent
    windows: tuple[FieldWindow, ...]

    def __post_init__(self):
        items = tuple(self.windows)
        if not items or any(type(w) is not FieldWindow for w in items):
            raise ValueError("Field source required")
        if len({w.problem for w in items}) != 1 or len({w.source for w in items}) != len(items):
            raise ValueError("Independent solutions or duplicate sources cannot be stitched")
        # Finest first. Only identically resolved peers need a stable name tie-break.
        ordered = sorted(items, key=lambda w: (w.spacing_m, w.source))
        for i, a in enumerate(ordered):
            if not self.domain.encloses(a.active):
                raise ValueError("Field coverage exceeds physical domain")
            for b in ordered[:i]:
                if not a.active.intersects(b.active):
                    continue
                if any(x < y for x, y in zip(a.spacing_m, b.spacing_m)):
                    raise ValueError("Incomparable overlapping grids require compatible spacing on every axis")
                for k, (low, high) in enumerate(zip(self.domain.low_m, self.domain.high_m)):
                    start = max(a.active.low_m[k], b.active.low_m[k])
                    end = min(a.active.high_m[k], b.active.high_m[k])
                    if ((start > low and start <= max(a.reliable.low_m[k], b.reliable.low_m[k]))
                            or (end < high and end >= min(a.reliable.high_m[k], b.reliable.high_m[k]))):
                        raise ValueError("Switch lacks trusted overlap on both sides, extend or bridge")
        if not self.domain.covered_by(w.active for w in ordered):
            raise ValueError("Hole in field coverage")
        object.__setattr__(self, "windows", tuple(ordered))

    def source_at(self, point_m):
        p = vector(point_m, 3)
        return next((w.source for w in self.windows if inside_faces(w.active_faces, p)), None)

    def require(self, accuracy):
        base, local = accuracy.cartesian_limits(self.domain)
        for extent, step in ((self.domain, base), *local):
            if not extent.covered_by(w.active for w in self.windows
                                     if all(x <= y for x, y in zip(w.spacing_m, step))):
                raise ValueError(f"Local or global resolution unmet at {step} m")
