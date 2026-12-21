"""Slow-turn and return-phase qualification for S1/S2."""
from dataclasses import dataclass

import numpy as np

from ...physics.quantities import real64
from ...tracing.crossings import linear_transitions


TRACK_PHASE_METHOD = "ordered-fast-turns-single-drift-reversal-v2"


def _half_cycles(target_k):
    k = real64(target_k)
    if k <= 0 or not (2*k).is_integer():
        raise ValueError("Specify a positive half-cycle target")
    return int(2*k)


@dataclass(frozen=True)
class StripePhase:
    phase_origin_time_s: float
    slow_turn_time_s: float
    phase_time_s: float
    slow_turn_y_m: float
    phase_y_m: float
    fast_turn_numbers: tuple[int, int]
    central_direction_z: int
    adjacent_slow_velocity_signs: tuple[int, int]

    def residual_m(self, *, turn_y_m, phase_y_m):
        return self.slow_turn_y_m - turn_y_m, self.phase_y_m - phase_y_m


def measure_stripe_phase(time_s, position_m, velocity_m_s, kinds, half_cycles, direction_z, *,
                         target_k, coverage_complete=True):
    """Use ordered native phase events from the first positive mirror turn.

    The slow-turn event is located by its own accepted vy sign-change bracket.
    Surrounding fast turns and the intervening signed centre crossing establish
    its topology. K is the number of full cycles from the native turn origin.
    """
    t, pos, vel = (np.asarray(column, dtype=float) for column in (time_s, position_m, velocity_m_s))
    kinds = np.asarray(kinds)
    counts = np.asarray(half_cycles)
    directions = np.asarray(direction_z)
    n, count = len(t), _half_cycles(target_k)
    if (not coverage_complete or t.shape != (n,) or pos.shape != (n, 3) or vel.shape != pos.shape
            or any(column.shape != (n,) for column in (kinds, counts, directions))
            or not np.isfinite(t).all() or not np.isfinite(pos).all() or not np.isfinite(vel).all()
            or np.any(np.diff(t) <= 0)):
        raise ValueError("stripe phase requires complete chronological event columns and a half-cycle target")
    phase_origin = np.flatnonzero(kinds == "mr_phase_origin")
    slow_events = np.flatnonzero(kinds == "mr_first_slow_turn")
    phase_events = np.flatnonzero(kinds == "mr_target_k")
    if len(phase_origin) != 1 or len(slow_events) != 1 or len(phase_events) != 1:
        raise ValueError("stripe phase requires unique origin, first slow turn, and target K")
    origin, slow, target = phase_origin[0], slow_events[0], phase_events[0]
    if not origin < slow < target or counts[target] != count or counts[origin] != 0:
        raise ValueError("stripe phases disagree with the declared ordering and K")
    fast = np.flatnonzero(np.isin(kinds, ("mr_phase_origin", "mr_fast_turn", "mr_target_k")))
    if len(fast) != count+1 or not np.array_equal(counts[fast], np.arange(len(fast))):
        raise ValueError("stripe fast-turn sequence is incomplete")
    if pos[origin, 2] <= 0 or np.any(pos[fast[:-1], 2] * pos[fast[1:], 2] >= 0):
        raise ValueError("stripe fast turns must alternate about the central plane")
    left = fast[fast < slow][-1]
    right = fast[fast > slow][0]
    center = np.flatnonzero((kinds == "mr_central_plane") & (t > t[left]) & (t < t[right]))
    if (len(center) != 1 or directions[center[0]] != np.sign(pos[right, 2] - pos[left, 2])
            or np.sign(vel[center[0], 2]) != directions[center[0]]
            or not vel[left, 1] > 0 > vel[right, 1]):
        raise ValueError("slow turn has no unique signed central-plane phase")
    return StripePhase(float(t[origin]), float(t[slow]), float(t[target]), float(pos[slow, 1]),
                       float(pos[target, 1]), (int(counts[left]), int(counts[right])),
                       int(directions[center[0]]), (int(np.sign(vel[left, 1])), int(np.sign(vel[right, 1]))))


def phase_from_track(track, *, target_k, after_time_s=-np.inf):
    """Locate interpolated phase events in a full-resolution centre track.

    after_time_s should be the accepted P2 reference crossing when available.
    The input must sample the fast crossings and both velocity reversals.
    """
    t, pos, vel = track.continuous_columns()
    if len(t) < 3:
        raise ValueError("stripe phase requires a complete ordered track and a half-cycle target")
    count = _half_cycles(target_k)
    events = []

    turns = [event for event in linear_transitions(track, vel[:, 2]) if event[0] > after_time_s]
    start = next((i for i, (_, pi, _, sign) in enumerate(turns) if pi[2] > 0 and sign < 0), None)
    if start is None or len(turns) - start <= count:
        raise ValueError("track ends before the complete Stripe fast phase")
    turns = turns[start:start + count + 1]
    for ordinal, (ti, pi, vi, sign) in enumerate(turns):
        if sign*pi[2] >= 0:
            raise ValueError("Unexpected axial reversal inside the selected branch")
        kind = {0: "mr_phase_origin", count: "mr_target_k"}.get(ordinal, "mr_fast_turn")
        events.append((ti, pi, vi, kind, ordinal, 0))

    begin, end = turns[0][0], turns[-1][0]
    for ti, pi, vi, sign in linear_transitions(track, pos[:, 2]):
        if begin < ti < end:
            events.append((ti, pi, vi, "mr_central_plane", 0, sign))
    for ti, pi, vi, sign in linear_transitions(track, vel[:, 1]):
        if begin < ti < end:
            if sign > 0:
                raise ValueError("Unexpected reverse drift turn inside the selected branch")
            events.append((ti, pi, vi, "mr_first_slow_turn", 0, 0))
    events.sort(key=lambda event: event[0])
    return measure_stripe_phase(*zip(*events), target_k=target_k)
