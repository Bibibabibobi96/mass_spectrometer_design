"""Slow-turn and return-phase qualification for S1/S2."""
from dataclasses import dataclass

import numpy as np

from ...physics.quantities import array64, integer, real64
from ...tracing.contacts import first_interior_sample, interior_samples
from ...tracing.crossings import linear_transitions, sampled_crossings
from ...tracing.terminal import State
from .prism_injection import measure_prism_handoff


TRACK_PHASE_METHOD = "same-flight-bounded-turns-directed-sections-metal-interior-v4"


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
                         target_k, mirror_regions_m, coverage_complete=True):
    """Use ordered native phase events from the first positive mirror turn.

    The slow-turn event is located by its own accepted vy sign-change bracket.
    Surrounding fast turns and the intervening signed centre crossing establish
    its topology. K is the number of full cycles from the native turn origin.
    """
    t, pos, vel = map(array64, (time_s, position_m, velocity_m_s))
    kinds = np.asarray(kinds)
    counts, directions = map(array64, (half_cycles, direction_z))
    n, count = len(t), _half_cycles(target_k)
    if (not coverage_complete or t.shape != (n,) or pos.shape != (n, 3) or vel.shape != pos.shape
            or any(column.shape != (n,) for column in (kinds, counts, directions))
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
    centers = np.flatnonzero(kinds == "mr_central_plane")
    if len(centers) != count or len(fast)+len(centers)+1 != n:
        raise ValueError("Require one central section per half cycle and no unknown events")
    if np.any(pos[centers, 2] != 0) or np.any(vel[fast, 2] != 0) or vel[slow, 1] != 0:
        raise ValueError("Native callback state disagrees with its localized zero crossing")
    _check_sections(t[fast], pos[fast, 2], t[centers], directions[centers],
                    vel[centers, 2], mirror_regions_m, 1)
    left = fast[fast < slow][-1]
    right = fast[fast > slow][0]
    center = centers[int(counts[left])]
    if not vel[left, 1] > 0 > vel[right, 1]:
        raise ValueError("slow turn has no unique signed central-plane phase")
    return StripePhase(float(t[origin]), float(t[slow]), float(t[target]), float(pos[slow, 1]),
                       float(pos[target, 1]), (int(counts[left]), int(counts[right])),
                       int(directions[center]), (1, -1))


def _check_sections(t, z, center_t, direction, vz, regions, side):
    bounds = array64(regions)
    if (bounds.shape != (2, 2) or np.any(bounds[:, 0] >= bounds[:, 1])
            or not bounds[0, 1] < 0 < bounds[1, 0] or integer(side) not in (-1, 1)):
        raise ValueError("Specify separate negative and positive mirror regions and initial side")
    sides = side*(-1)**np.arange(len(t))
    lo, hi = bounds[(sides > 0).astype(int)].T
    if np.any((z < lo) | (z > hi)):
        raise ValueError("Unexpected axial reversal outside the selected mirror")
    if (len(center_t) != len(t)-1 or np.any(center_t <= t[:-1]) or np.any(center_t >= t[1:])
            or not np.array_equal(direction, sides[1:]) or not np.array_equal(np.sign(vz), direction)):
        raise ValueError("Require a unique directed central crossing between successive mirror turns")


@dataclass(frozen=True)
class FastPass:
    particle_id: int
    entry_time_s: float
    turns: tuple[State, ...]
    centers: tuple[State, ...]
    slow_turns: tuple[tuple[int, State], ...]

    @property
    def branch(self):
        times = [s.time_s for s in self.turns]
        slow = tuple((int(np.searchsorted(times, s.time_s)), sign) for sign, s in self.slow_turns)
        return (int(np.sign(self.turns[0].position_m[2])), len(self.centers), slow)

    def stripe_phase(self) -> StripePhase:
        """Only the positive-mirror branch with one resolved forward-to-return turn."""
        first_side, _, slow_branch = self.branch
        if first_side != 1:
            raise ValueError("Dual-stripe phase starts at the positive mirror")
        if any(sign > 0 for sign, _ in self.slow_turns):
            raise ValueError(f"Unexpected reverse drift turn among {len(self.slow_turns)} slow turns")
        if len(self.slow_turns) != 1:
            raise ValueError("Require one slow turn per stripe passage")
        slow = self.slow_turns[0][1]
        i = slow_branch[0][0]
        left, right = self.turns[i-1:i+1]
        if not left.time_s < slow.time_s < right.time_s or not left.velocity_m_s[1] > 0 > right.velocity_m_s[1]:
            raise ValueError("Unresolved slow-turn bracket")
        return StripePhase(self.turns[0].time_s, slow.time_s, self.turns[-1].time_s, slow.position_m[1],
                           self.turns[-1].position_m[1], (i-1, i),
                           int(np.sign(self.centers[i-1].velocity_m_s[2])), (1, -1))

    def mirror_peaks(self) -> tuple[State, State]:
        """Observed y maxima at adjacent fast turns, one per mirror, in time order.

        Compare like phases only. This diagnostic never replaces a velocity zero
        or qualifies a path for a single-turn fit.
        """
        indices = []
        for side in (0, 1):
            y = np.array([s.position_m[1] for s in self.turns[side::2]])
            if len(y) < 3:
                raise ValueError("Need three visits per mirror to bracket a sampled maximum")
            peak = int(np.argmax(y))
            steps = np.diff(y)
            if (peak in (0, len(y)-1) or not np.all(steps[:peak] > 0)
                    or not np.all(steps[peak:] < 0)):
                raise ValueError("Require one strict interior maximum on each mirror")
            indices.append(2*peak+side)
        i, j = sorted(indices)
        if j != i+1:
            raise ValueError("Mirror maxima do not occupy adjacent half cycles")
        return self.turns[i], self.turns[j]


def _check_material(track, end_s, geometry, contains):
    if geometry is None and contains is None:
        return
    first = first_interior_sample(interior_samples(track, geometry, contains=contains))
    if first is not None and track.time_s[first[0]] <= end_s:
        raise ValueError(f"Particle {track.particle_id} recorded inside {sorted(first[1])} "
                         f"at {track.time_s[first[0]]} s before completing the return")


def fast_pass(track, *, after_time_s, target_k, first_side, mirror_regions_m, max_bracket_s=None,
              geometry=None, contains=None):
    """From the first axial reversal after an identified entry. No skipping to a better pass."""
    _, pos, vel = track.continuous_columns()
    count, gate = _half_cycles(target_k), real64(after_time_s)
    if not track.time_s[0] <= gate < track.time_s[-1]:
        raise ValueError("Entry outside recorded track")

    def transitions(values):
        for ti, pi, vi, sign in linear_transitions(track, values, max_bracket_s=max_bracket_s):
            if ti > gate:
                yield sign, State(ti, pi, vi)

    turns = []
    for sign, state in transitions(vel[:, 2]):
        if sign*state.position_m[2] >= 0:
            raise ValueError("Unexpected axial reversal inside the selected branch")
        turns.append(state)
        if len(turns) == count+1:
            break
    if len(turns) != count+1:
        raise ValueError("track ends before the complete Stripe fast phase")
    _check_material(track, turns[-1].time_s, geometry, contains)

    def between(values):
        return tuple((d, s) for d, s in transitions(values) if turns[0].time_s < s.time_s < turns[-1].time_s)

    centers = between(pos[:, 2])
    _check_sections(np.array([s.time_s for s in turns]), np.array([s.position_m[2] for s in turns]),
                    np.array([s.time_s for _, s in centers]), [d for d, _ in centers],
                    [s.velocity_m_s[2] for _, s in centers], mirror_regions_m, first_side)
    return FastPass(track.end.particle_id, gate, tuple(turns), tuple(s for _, s in centers), between(vel[:, 1]))


def stripe_passage(track, *, target_k, handoff, max_bracket_s=None, geometry=None, contains=None):
    """Start the return phase at the measured P2 crossing on this same track."""
    entry = measure_prism_handoff(track, stage="second_prism", max_bracket_s=max_bracket_s, **handoff)
    regions = handoff["negative_mirror_bounds_z_m"], handoff["positive_mirror_bounds_z_m"]
    path = fast_pass(track, after_time_s=entry.time_s, target_k=target_k, first_side=1,
                     mirror_regions_m=regions, max_bracket_s=max_bracket_s, geometry=geometry, contains=contains)
    return entry, path


def passes_from_track(track, *, entrance, direction, targets_k, first_side, mirror_regions_m,
                      max_bracket_s=None, geometry=None, contains=None):
    """Every directed crossing of the dedicated entrance must launch exactly one declared pass."""
    targets = tuple(targets_k)
    if not targets or integer(direction) not in (-1, 1):
        raise ValueError("Specify a directed entry and a phase target per pass")
    entries = [t for t, _, _, d in sampled_crossings(track, entrance, max_bracket_s=max_bracket_s)
               if d == direction]
    if len(entries) != len(targets):
        raise ValueError("Missing or extra directed entry into the analyzer")
    paths = []
    for entry, k in zip(entries, targets, strict=True):
        if paths and entry <= paths[-1].turns[-1].time_s:
            raise ValueError("Re-entry before completion of the previous phase")
        paths.append(fast_pass(track, after_time_s=entry, target_k=k, first_side=first_side,
                               mirror_regions_m=mirror_regions_m, max_bracket_s=max_bracket_s))
    _check_material(track, paths[-1].turns[-1].time_s, geometry, contains)
    return tuple(paths)
