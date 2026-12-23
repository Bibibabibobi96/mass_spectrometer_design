"""Motion-induced contributions only. No collection impulse or implicit charge at cutoff."""

import numpy as np

from ..physics.quantities import array64, gap_exceeded, real64
from ..physics.signals import Intervals, Sensitivity, Waveform
from ..tracing.motion import SampledTrack


def _charge(track, sensitivity, charge_c):
    if (not isinstance(track, SampledTrack) or type(sensitivity) is not Sensitivity or
            not np.array_equal(track.position_m, sensitivity.positions_m)):
        raise ValueError("Bind a normalized response to the actual ordered trajectory locations")
    # Explicit per-state values allow charge changes at colocated before/after pairs.
    if charge_c is None:
        if track.origin is None:
            raise ValueError("Specify the signed charge or a bound single-species birth")
        charge_c = track.origin.source.species.charge_c
    q = array64(charge_c)
    if q.ndim and (q.shape != track.time_s.shape or np.any((np.diff(q) != 0) & (np.diff(track.time_s) > 0))):
        raise ValueError("Split motion at each documented change of charge")
    return np.broadcast_to(q, track.time_s.shape)


def induced_charge(track, sensitivity, *, max_gap_s, charge_c=None):
    """One signed charge per positive-duration span. Unresolved spans remain missing."""
    q = _charge(track, sensitivity, charge_c)
    psi, t = sensitivity.psi, track.time_s
    if psi is None:
        raise ValueError("Integrated charge requires weighting potentials")
    keep = t[1:] > t[:-1]
    dq = -q[:-1]*np.diff(psi)
    dq[gap_exceeded(t[:-1], t[1:], max_gap_s)] = np.nan
    if not track.end.complete:
        dq[:] = np.nan
    return Intervals(sensitivity.terminal, t[:-1][keep], t[1:][keep], dq[keep], "C")


def induced_current(track, sensitivity, *, charge_c=None, side=None):
    """Point current, positive for increasing electrode image charge."""
    q = _charge(track, sensitivity, charge_c)
    if sensitivity.per_m is None or side not in ("before", "after", None) or side is None and track.has_jumps:
        raise ValueError("Point current requires weighting vectors and a side at jumps")
    i = q*np.einsum("ij,ij->i", track.velocity_m_s, sensitivity.per_m)
    dt = np.diff(track.time_s)
    keep = np.r_[True, dt > 0] if side == "before" else np.r_[dt > 0, True]
    return Waveform(sensitivity.terminal, track.time_s[keep], i[keep], "A")


def capacitive_charge(drive, capacitance_f, *, terminal):
    """Signed coupling coefficient. Finite voltage changes transfer charge, not point peaks."""
    if drive.unit != "V" or drive.aperture_s:
        raise ValueError("Use instantaneous applied volts")
    return Intervals(terminal, drive.time_s[:-1], drive.time_s[1:],
                     real64(capacitance_f)*np.diff(drive.values), "C", scope=drive.scope)
