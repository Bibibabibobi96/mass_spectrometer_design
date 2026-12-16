"""SI geometry for extruded circular and rectangular electrode bodies."""

from dataclasses import dataclass
from math import hypot, isfinite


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
        if (len(self.center_m) != 2 or not all(map(isfinite, (*self.center_m, self.z_min_m, self.z_max_m)))
                or self.z_min_m >= self.z_max_m):
            raise ValueError("实体中心须有限且轴向跨度须为正")
        for profile in (self.outer, self.inner):
            if profile is not None:
                widths = profile if isinstance(profile, tuple) else (profile,)
                if len(widths) not in (1, 2) or not all(isfinite(x) and x > 0 for x in widths):
                    raise ValueError("截面尺寸须为有限正值")
        if self.inner is not None:
            if isinstance(self.outer, tuple) != isinstance(self.inner, tuple):
                raise ValueError("内外截面类型须一致")
            outer = self.outer if isinstance(self.outer, tuple) else (self.outer,)
            inner = self.inner if isinstance(self.inner, tuple) else (self.inner,)
            if not all(i < o for i, o in zip(inner, outer, strict=True)):
                raise ValueError("内截面须严格小于外截面")
        for center, size in self.cuts_m:
            if (len(center) != 3 or len(size) != 3 or not all(map(isfinite, center))
                    or not all(isfinite(x) and x > 0 for x in size)):
                raise ValueError("切除盒须指定有限中心和正尺寸")

    def contains(self, point_m):
        """Strict interior, excluding the boundary and through-holes."""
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
