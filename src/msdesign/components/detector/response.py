"""Inward crossings on a finite detector face."""
import numpy as np

from ...tracing.crossings import sampled_crossings
from ...tracing.terminal import State


def incident_crossing(track, *, plane, after_time_s=-np.inf):
    """First inward crossing through the declared finite aperture."""
    if plane.radius_m is None and plane.half_widths_m is None:
        raise ValueError("Detector entrance requires finite aperture")
    for time, point, velocity, sign in sampled_crossings(track, plane):
        if time > after_time_s and sign < 0:
            return State(time, point, velocity)
    raise ValueError("no inward detector incident aperture crossing")
