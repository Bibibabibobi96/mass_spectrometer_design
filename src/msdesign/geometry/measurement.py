"""An oriented physical site. Sampling density and fields are independent inputs."""

from dataclasses import dataclass, field

import numpy as np

from .placement import Placement
from ..physics.quantities import array64, real64


@dataclass(frozen=True)
class Section:
    frame: Placement = field(default_factory=Placement)
    radius_m: float | None = None

    def __post_init__(self):
        if type(self.frame) is not Placement or self.radius_m is not None and real64(self.radius_m) <= 0:
            raise ValueError("Expected an oriented site and optional positive reference radius")
        if self.radius_m is not None:
            object.__setattr__(self, "radius_m", float(self.radius_m))

    def grid_m(self, x_m, y_m, z_m=0.):
        """Broadcast local coordinates. Use singleton dimensions for independent axes."""
        return self.frame.position(np.stack(np.broadcast_arrays(*map(array64, (x_m, y_m, z_m))), axis=-1))

    def polar_m(self, radius_m, angle_rad):
        r, t = array64(radius_m), array64(angle_rad)
        if np.any(r < 0):
            raise ValueError("Expected nonnegative radial positions")
        return self.grid_m(r*np.cos(t), r*np.sin(t))

    def line_m(self, distances_m):
        return self.grid_m(0., 0., distances_m)
