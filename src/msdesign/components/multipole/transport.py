"""Phase and projected beam quality on a forward exit of an installed RF guide."""

import numpy as np

from ...analysis.phase_space import circular_mean, transverse


def exit_statistics(arrivals, *, placement, rf, min_axial_speed_m_s):
    """Use a single forward crossing per ion and the carrier phase on the experiment clock."""
    arrivals.require_recorded_window()
    plane, direction, number = arrivals.event_scope()
    if (number is None or direction != 1
            or not np.allclose(placement.local_vector(plane.normal), (0, 0, 1), atol=1e-12, rtol=0)):
        raise ValueError("Specify positive local multipole exit and crossing number")
    if rf.stop_s is not None and np.any(arrivals.time_s >= rf.stop_s):
        raise ValueError("Separate post-quench samples from RF phase analysis")
    arrivals.source.require_population()
    weights = arrivals.source.weight[arrivals.parent_rows]
    beam = transverse(placement.local_position(arrivals.position_m),
                      placement.local_vector(arrivals.velocity_m_s), weights=weights,
                      direction=1, min_axial_speed_m_s=min_axial_speed_m_s)
    return beam, circular_mean(rf.phase_at(arrivals.time_s), weights=weights)
