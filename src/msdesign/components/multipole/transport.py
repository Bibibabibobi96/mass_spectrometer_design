"""Phase and projected beam quality on a forward exit of an installed RF guide."""

import numpy as np

from ...analysis.optics.phase_space import circular_mean, transverse
from ...physics.kinematics import speed_m_s
from ...physics.quantities import array64, real64


def transit_cycles(species, *, length_m, axial_energy_j, frequency_hz):
    """Constant forward speed and carrier. Use measured visits for the actual count."""
    length, frequency = real64(length_m), real64(frequency_hz)
    speed = speed_m_s(species, axial_energy_j)
    if min(length, frequency) <= 0 or np.any(speed <= 0):
        raise ValueError("Require positive length, frequency and axial energy")
    return length*frequency/speed


def carrier_cycles(rf, entry_s, exit_s):
    """Count carrier cycles during an observed visit, clipping only at a known quench."""
    a, b = array64(entry_s), array64(exit_s)
    if a.shape != b.shape or np.any(b < a):
        raise ValueError("Pair times in visit order")
    if rf.stop_s is not None:
        b = np.maximum(a, np.minimum(b, rf.stop_s))
    return (rf.phase_at(b)-rf.phase_at(a))/(2*np.pi)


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
