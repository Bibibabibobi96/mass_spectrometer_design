"""SI geometry for extruded circular and rectangular electrode bodies."""

from dataclasses import dataclass, replace
from math import hypot
from numbers import Real

from ..physics.quantities import real64, vector


def _profile(value):
    if isinstance(value, Real):
        radius = real64(value)
        if radius <= 0:
            raise ValueError("圆形半径须为正")
        return radius
    if value is None:
        raise ValueError("须指定外截面")
    widths = vector(value, 2)
    if min(widths) <= 0:
        raise ValueError("矩形半宽须为正")
    return widths


@dataclass(frozen=True)
class Electrode:
    """Lengths in metres. Scalar outer/inner are radii, pairs are rectangular
    half-widths. Each cut gives a centre and the full three-dimensional size.
    """
    name: str
    group: str
    z_min_m: float
    z_max_m: float
    outer: float | tuple[float, float]
    center_m: tuple[float, float] = (0., 0.)
    inner: float | tuple[float, float] | None = None
    cuts_m: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = ()

    def __post_init__(self):
        if not all(isinstance(value, str) and value.strip() for value in (self.name, self.group)):
            raise ValueError("实体名称和电势组须为非空字符串")
        object.__setattr__(self, "center_m", vector(self.center_m, 2))
        object.__setattr__(self, "z_min_m", real64(self.z_min_m))
        object.__setattr__(self, "z_max_m", real64(self.z_max_m))
        if self.z_min_m >= self.z_max_m:
            raise ValueError("实体中心须有限且轴向跨度须为正")
        object.__setattr__(self, "outer", _profile(self.outer))
        if self.inner is not None:
            object.__setattr__(self, "inner", _profile(self.inner))
            if isinstance(self.outer, tuple) != isinstance(self.inner, tuple):
                raise ValueError("内外截面类型须一致")
            outer = self.outer if isinstance(self.outer, tuple) else (self.outer,)
            inner = self.inner if isinstance(self.inner, tuple) else (self.inner,)
            if not all(i < o for i, o in zip(inner, outer, strict=True)):
                raise ValueError("内截面须严格小于外截面")
        cuts = tuple((vector(center, 3), vector(size, 3)) for center, size in self.cuts_m)
        if any(min(size) <= 0 for _, size in cuts):
            raise ValueError("切除盒须指定有限中心和正尺寸")
        object.__setattr__(self, "cuts_m", cuts)

    @property
    def half_widths_m(self):
        return self.outer if isinstance(self.outer, tuple) else (self.outer, self.outer)

    @property
    def bounds_m(self):
        """Outer envelope before bore and box cuts."""
        x, y = self.center_m
        rx, ry = self.half_widths_m
        return (x-rx, y-ry, self.z_min_m), (x+rx, y+ry, self.z_max_m)

    def translated(self, offset_m):
        dx, dy, dz = vector(offset_m, 3)
        if dx == dy == dz == 0:
            return self
        x, y = self.center_m
        cuts = tuple(((a+dx, b+dy, c+dz), size) for (a, b, c), size in self.cuts_m)
        return replace(self, center_m=(x+dx, y+dy), cuts_m=cuts,
                       z_min_m=self.z_min_m+dz, z_max_m=self.z_max_m+dz)

    def contains(self, point_m):
        """Strict interior, excluding the boundary and through-holes."""
        point_m = vector(point_m, 3)
        x, y, z = point_m
        dx, dy = x - self.center_m[0], y - self.center_m[1]

        def margin(profile):
            if isinstance(profile, tuple):
                return min(profile[0] - abs(dx), profile[1] - abs(dy))
            return profile - hypot(dx, dy)

        return (self.z_min_m < z < self.z_max_m and margin(self.outer) > 0
                and (self.inner is None or margin(self.inner) < 0)
                and not any(all(abs(p-c) <= s/2 for p, c, s in zip(point_m, center, size))
                            for center, size in self.cuts_m))
