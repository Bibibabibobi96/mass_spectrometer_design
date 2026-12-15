"""Slow-turn and return-phase qualification for S1/S2."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class StripeMeasurement:
    turn_y_m: float
    phase_y_m: float
    turn_time_s: float
    phase_time_s: float

    def residual_m(self, *, turn_y_m, phase_y_m):
        return self.turn_y_m - turn_y_m, self.phase_y_m - phase_y_m


def measure_stripe(time_s, y_m, vy_m_s, *, entry_time_s, phase_time_s) -> StripeMeasurement:
    """Locate a slow turn across an accepted positive-to-negative velocity bracket."""
    time, y, vy = (np.asarray(column, dtype=float) for column in (time_s, y_m, vy_m_s))
    if (time.ndim != 1 or len(time) < 2 or time.shape != y.shape or time.shape != vy.shape
            or np.any(np.diff(time) <= 0) or not np.isfinite([time, y, vy]).all()
            or not isfinite(entry_time_s) or not isfinite(phase_time_s)
            or not time[0] <= entry_time_s < phase_time_s <= time[-1]):
        raise ValueError("stripe measurement requires ordered, finite and covering samples")
    found = np.flatnonzero((time[:-1] >= entry_time_s) & (time[1:] <= phase_time_s)
                           & (vy[:-1] > 0) & (vy[1:] <= 0))
    if len(found) != 1:
        raise ValueError("stripe measurement requires one forward slow turn")
    index = found[0]
    fraction = vy[index] / (vy[index] - vy[index + 1])
    turn_t = time[index] + fraction * (time[index + 1] - time[index])
    turn_y = y[index] + fraction * (y[index + 1] - y[index])
    return StripeMeasurement(float(turn_y), float(np.interp(phase_time_s, time, y)),
                             float(turn_t), phase_time_s)


def stripe_correction(residual_m, jacobian_m_v, *, voltages_v, bounds_v, corrections_used=0):
    """One bounded S1/S2 proposal from a measured local response."""
    if corrections_used != 0:
        return None
    r, jac, v, bounds = map(lambda value: np.asarray(value, dtype=float),
                            (residual_m, jacobian_m_v, voltages_v, bounds_v))
    if (r.shape != (2,) or jac.shape != (2, 2) or v.shape != (2,) or bounds.shape != (2, 2)
            or not all(np.isfinite(value).all() for value in (r, jac, v, bounds))
            or np.any(bounds[:, 0] > v) or np.any(bounds[:, 1] < v)):
        raise ValueError("invalid S1/S2 response or voltage bounds")
    if np.linalg.matrix_rank(jac) < 2:
        return None
    delta = np.linalg.solve(jac, -r)
    limits = np.where(delta > 0, bounds[:, 1] - v, v - bounds[:, 0])
    nonzero = delta != 0
    if not np.any(nonzero):
        return None
    step = min(1., np.min(limits[nonzero] / np.abs(delta[nonzero])))
    return tuple(map(float, v + step * delta)) if step > 0 else None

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
    n = len(t)
    if (not coverage_complete or t.shape != (n,) or pos.shape != (n, 3) or vel.shape != pos.shape
            or any(column.shape != (n,) for column in (kinds, counts, directions))
            or not np.isfinite(t).all() or not np.isfinite(pos).all() or not np.isfinite(vel).all()
            or np.any(np.diff(t) <= 0) or not isfinite(target_k) or target_k <= 0
            or not float(2 * target_k).is_integer()):
        raise ValueError("stripe phase requires complete chronological event columns and a half-cycle target")
    phase_origin = np.flatnonzero(kinds == "mr_phase_origin")
    slow_events = np.flatnonzero(kinds == "mr_first_slow_turn")
    phase_events = np.flatnonzero(kinds == "mr_target_k")
    if len(phase_origin) != 1 or len(slow_events) != 1 or len(phase_events) != 1:
        raise ValueError("stripe phase requires unique origin, first slow turn, and target K")
    origin, slow, target = phase_origin[0], slow_events[0], phase_events[0]
    if not origin < slow < target or counts[target] != 2 * target_k or counts[origin] != 0:
        raise ValueError("stripe phases disagree with the declared ordering and K")
    fast = np.flatnonzero(np.isin(kinds, ("mr_phase_origin", "mr_fast_turn", "mr_target_k")))
    if not np.array_equal(counts[fast], np.arange(int(2 * target_k) + 1)):
        raise ValueError("stripe fast-turn sequence is incomplete")
    if pos[origin, 2] <= 0 or np.any(pos[fast[:-1], 2] * pos[fast[1:], 2] >= 0):
        raise ValueError("stripe fast turns must alternate about the central plane")
    left = fast[fast < slow][-1]
    right = fast[fast > slow][0]
    center = np.flatnonzero((kinds == "mr_central_plane") & (t > t[left]) & (t < t[right]))
    if (len(center) != 1 or directions[center[0]] != np.sign(pos[right, 2] - pos[left, 2])
            or np.sign(vel[center[0], 2]) != directions[center[0]]
            or min(abs(vel[left, 1]), abs(vel[right, 1])) == 0):
        raise ValueError("slow turn has no unique signed central-plane phase")
    return StripePhase(float(t[origin]), float(t[slow]), float(t[target]), float(pos[slow, 1]),
                       float(pos[target, 1]), (int(counts[left]), int(counts[right])),
                       int(directions[center[0]]), (int(np.sign(vel[left, 1])), int(np.sign(vel[right, 1]))))


def phase_from_track(time_s, position_m, velocity_m_s, *, target_k,
                     after_time_s=-np.inf, coverage_complete=True):
    """Locate interpolated phase events in a full-resolution centre track.

    after_time_s should be the accepted P2 reference crossing when available.
    The input must sample the fast crossings and both velocity reversals.
    """
    t, pos, vel = (np.asarray(column, dtype=float) for column in (time_s, position_m, velocity_m_s))
    if (t.ndim != 1 or len(t) < 3 or pos.shape != (len(t), 3) or vel.shape != pos.shape
            or not np.isfinite(t).all() or not np.all(np.diff(t) > 0)
            or not np.isfinite(pos).all() or not np.isfinite(vel).all() or not coverage_complete
            or not isfinite(target_k) or target_k <= 0 or not float(2 * target_k).is_integer()):
        raise ValueError("stripe phase requires a complete ordered track and a half-cycle target")
    count = int(2 * target_k)
    events = []

    def brackets(values):
        for index in np.flatnonzero((values[:-1] * values[1:] <= 0) & (values[:-1] != 0)):
            if values[index + 1] == 0 and (
                    index + 2 == len(values) or values[index] * values[index + 2] >= 0):
                continue
            fraction = values[index] / (values[index] - values[index + 1])
            ti = t[index] + fraction * (t[index + 1] - t[index])
            pi = pos[index] + fraction * (pos[index + 1] - pos[index])
            vi = vel[index] + fraction * (vel[index + 1] - vel[index])
            sign = 1 if values[index] < 0 else -1
            yield ti, pi, vi, sign

    turns = [(ti, pi, vi) for ti, pi, vi, sign in brackets(vel[:, 2])
             if ti > after_time_s and sign * pi[2] < 0]
    start = next((index for index, (_, pi, _) in enumerate(turns) if pi[2] > 0), None)
    if start is None or len(turns) - start <= count:
        raise ValueError("track ends before the complete Stripe fast phase")
    turns = turns[start:start + count + 1]
    for ordinal, (ti, pi, vi) in enumerate(turns):
        kind = {0: "mr_phase_origin", count: "mr_target_k"}.get(ordinal, "mr_fast_turn")
        events.append((ti, pi, vi, kind, ordinal, 0))

    begin, end = turns[0][0], turns[-1][0]
    for ti, pi, vi, sign in brackets(pos[:, 2]):
        if begin < ti < end:
            events.append((ti, pi, vi, "mr_central_plane", 0, sign))
    for ti, pi, vi, sign in brackets(vel[:, 1]):
        if begin < ti < end and sign < 0:
            events.append((ti, pi, vi, "mr_first_slow_turn", 0, 0))
            break
    events.sort(key=lambda event: event[0])
    return measure_stripe_phase(*zip(*events), target_k=target_k)
