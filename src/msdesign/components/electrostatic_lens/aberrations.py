"""Meridional fan diagnostics between specified sections of a static round lens."""

import numpy as np

from ...analysis.sensitivity import fit_response, power_terms
from ...physics.quantities import real64


def parallel_fan(passage, *, axis, reference_energy_j, slope_atol, transverse_atol_m):
    """Fit height and elapsed time against 1, h, h², h³, dK/K, h dK/K, in SI.

    Specify the scan axis and bound contamination from input tilt and the other plane.
    Require all probes. Leave asymmetry in the response even for a nominally round lens.
    """
    k, slope, offset = map(real64, (reference_energy_j, slope_atol, transverse_atol_m))
    if axis not in ("x", "y") or k <= 0 or min(slope, offset) < 0:
        raise ValueError("Specify axis, positive reference energy and nonnegative fan tolerances")
    m = passage.members
    if len(m.common_ids) != m.population.count:
        raise ValueError("A truncated fan cannot identify the original response")
    i = 0 if axis == "x" else 2
    rays = passage.entrance
    if np.any(abs(rays[:, 1::2]) > slope) or np.any(abs(rays[:, 2-i]) > offset):
        raise ValueError("Require a parallel fan in one meridional plane")
    h = rays[:, i]
    delta = (passage.kinetic_in_j-k)/k
    support = m.weights > 0
    if not (np.any(h[support] < 0) and np.any(h[support] > 0)
            and np.ptp(delta[support]) > 32*np.finfo(float).eps*max(1., np.max(abs(delta[support])))):
        raise ValueError("Resolve both signs of height and distinct kinetic energies")
    basis = power_terms(np.column_stack((h, delta)), ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1)))
    return fit_response(basis, np.column_stack((passage.exit[:, i], passage.duration_s)), weights=m.weights)
