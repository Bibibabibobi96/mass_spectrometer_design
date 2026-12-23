"""Sampled motion in the experiment frame, independent of file and solver formats."""

from dataclasses import dataclass, field, replace

import numpy as np

from ..particles.release import ParticleRelease, id64, ids, numeric
from ..physics.quantities import array64, immutable, real64
from .terminal import State, StopReason, TrackEnd, checked_ends


def gap_exceeded(left_s, right_s, max_gap_s):
    """Compare durations only. Charge each endpoint half its spacing towards the other."""
    limit = real64(max_gap_s)
    if limit <= 0:
        raise ValueError("Maximum sample gap must be positive")
    left_s, right_s = array64(left_s), array64(right_s)
    dt = right_s-left_s
    left = np.nextafter(left_s, np.inf)-left_s
    right = right_s-np.nextafter(right_s, -np.inf)
    return (dt > limit) & ((dt-limit > .5*(left+right)) | (np.maximum(left, right) > limit))


def breaks(time_s, max_gap_s):
    """First row after each gap or two-sided action. Keep the experiment clock intact."""
    t = array64(time_s)
    if t.ndim != 1 or np.any(t[1:] < t[:-1]):
        raise ValueError("Order samples by experiment time")
    return 1+np.flatnonzero(gap_exceeded(t[:-1], t[1:], max_gap_s) | (t[:-1] == t[1:]))


@dataclass(frozen=True, eq=False, slots=True)
class MotionOrigin:
    """One result's shared birth reference. A trial key comes from its owner, never a path."""
    source: ParticleRelease
    trial: str | None = None

    def __post_init__(self):
        if not isinstance(self.source, ParticleRelease):
            raise TypeError("Bind motion to birth population")
        if self.trial is not None and (not isinstance(self.trial, str) or not self.trial.strip()):
            raise ValueError("Specify motion trial ID")

    def require_same(self, other):
        if self is other:
            return
        if other is None or self.trial is None or self.trial != other.trial:
            raise ValueError("Cannot mix motion evidence across trials")
        self.source.require_same_births(other.source)

    def sample_key(self, particle_id):
        """Use the same external row identity as trajectory and display selections."""
        self.source.rows_for([particle_id], coverage="subset")
        return None if self.trial is None else (self.trial, self.source.birth_digest, int(particle_id))


@dataclass(frozen=True, eq=False)
class SampledTrack:
    """One particle. Two states at the same time and position denote an instantaneous jump."""

    time_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    end: TrackEnd
    origin: MotionOrigin | None = field(default=None, kw_only=True, repr=False)
    has_jumps: bool = field(init=False)

    def __post_init__(self):
        t = array64(self.time_s)
        if type(self.end) is not TrackEnd:
            raise ValueError("Track requires original particle ID and termination evidence")
        if self.origin is not None and type(self.origin) is not MotionOrigin:
            raise TypeError("Producer must bind track provenance")
        if t.ndim != 1 or not t.size or np.any(np.diff(t) < 0):
            raise ValueError("Expected nonempty time-ordered track")
        object.__setattr__(self, "time_s", immutable(t))
        for name in ("position_m", "velocity_m_s"):
            object.__setattr__(self, name, numeric(getattr(self, name), (len(t), 3)))
        jumps = np.flatnonzero(np.diff(t) == 0)
        object.__setattr__(self, "has_jumps", bool(jumps.size))
        if (np.any(np.diff(jumps) == 1) or np.any(self.position_m[jumps] != self.position_m[jumps+1])
                or np.any(np.all(self.velocity_m_s[jumps] == self.velocity_m_s[jumps+1], axis=1))):
            raise ValueError("Simultaneous states require one colocated before/after pair")
        last = State(t[-1], self.position_m[-1], self.velocity_m_s[-1])
        if self.end.last is not None and self.end.last != last:
            raise ValueError("Track endpoint differs from final state")
        if self.end.last is None:
            object.__setattr__(self, "end", replace(self.end, last=last))

    @property
    def particle_id(self):
        return self.end.particle_id

    def window_rows(self, start_s, stop_s, *, mask=None):
        """Original rows in a closed interval. A region filter never certifies the joins."""
        start, stop = real64(start_s), real64(stop_s)
        if stop < start:
            raise ValueError("Reversed motion window")
        lo = self.time_s.searchsorted(start)
        hi = self.time_s.searchsorted(stop, side="right")
        if mask is None:
            return np.arange(lo, hi)
        selected = np.asarray(mask)
        if selected.dtype != bool or selected.shape != self.time_s.shape:
            raise ValueError("Require one selection flag per original state")
        return lo + np.flatnonzero(selected[lo:hi])

    def _samples(self, times, columns, side, max_gap_s, method="linear", *, with_rows=False):
        if side not in (None, "before", "after"):
            raise ValueError("Specify before or after for simultaneous states")
        if method not in ("linear", "hermite"):
            raise ValueError("Choose linear or smooth position-velocity Hermite interpolation")
        t = self.time_s
        # Exact jumps have two indices in reverse order. Interior times bracket
        # the previous post-interaction state and the next pre-interaction one.
        left = np.searchsorted(t, times, side="right") - 1
        right = np.searchsorted(t, times)
        exact = left >= right
        if side is None and np.any(left > right):
            raise ValueError("Select before or after instantaneous interaction")
        between = (left >= 0) & (right < len(t)) & ~exact
        rows = np.flatnonzero(between)
        if max_gap_s is None:
            rows = rows[:0]
        else:
            gap = gap_exceeded(t[left[rows]], t[right[rows]], max_gap_s)
            rows = rows[~gap] if self.end.complete else rows[:0]
        a, b = left[rows], right[rows]
        fraction = ((times[rows]-t[a])/(t[b]-t[a]))[:, None]
        if method == "hermite" and len(rows):
            # Evaluate the cubic and its derivative on this bracket only.
            p, v = self.position_m, self.velocity_m_s
            h, u = (t[b]-t[a])[:, None], fraction
            slope = (p[b]-p[a])/h
            c, d = 3*slope-2*v[a]-v[b], v[a]+v[b]-2*slope
        source = left if side == "after" else right
        for values in columns:
            result = np.full((len(times), 3), np.nan)
            result[exact] = values[source[exact]]
            if method == "linear":
                result[rows] = (1-fraction)*values[a]+fraction*values[b]
            elif len(rows):
                result[rows] = (p[a]+h*u*(v[a]+u*(c+u*d)) if values is self.position_m
                                else v[a]+u*(2*c+3*u*d))
            yield result
        if with_rows:
            source[~exact] = -2
            source[rows] = -1
            yield immutable(source)

    def state_at(self, time_s, *, side=None, max_gap_s=None, method="linear"):
        """Exact by default. Use Hermite only on independently established smooth spans."""
        t = real64(time_s)
        p, v = self._samples(np.array([t]), (self.position_m, self.velocity_m_s), side, max_gap_s, method)
        return None if np.isnan(p[0, 0]) else State(t, p[0], v[0])

    def positions_at(self, time_s, *, max_gap_s=None, method="linear"):
        """Sample positions alone. The two sides of an instantaneous jump coincide."""
        times = array64(time_s)
        if times.ndim != 1:
            raise ValueError("Specify one column of experiment times")
        points, = self._samples(times, (self.position_m,), "before", max_gap_s, method)
        return points

    def states_at(self, time_s, *, side, max_gap_s=None, method="linear", with_rows=False):
        """Position and velocity. Optional original rows use -1 for interpolation and -2 for gaps."""
        times = array64(time_s)
        if times.ndim != 1 or side not in ("before", "after"):
            raise ValueError("Specify one time column and before or after")
        return tuple(self._samples(times, (self.position_m, self.velocity_m_s), side, max_gap_s, method,
                                   with_rows=with_rows))

    def breaks(self, max_gap_s):
        """None certifies individual samples only, including when a gap limit was supplied."""
        cuts = breaks(self.time_s, max_gap_s)
        return cuts if self.end.complete else None

    def segments(self, max_gap_s):
        """Half-open runs including singletons. An incomplete history certifies no joins."""
        cuts = self.breaks(max_gap_s)
        if cuts is None:
            return ()
        edges = [0, *cuts.tolist(), len(self.time_s)]
        return tuple(zip(edges, edges[1:]))

    def continuous_columns(self):
        """For methods that require one uninterrupted, strictly increasing history."""
        if not self.end.complete or len(self.time_s) < 2 or self.has_jumps:
            raise ValueError("Require complete increasing track without jumps")
        return self.time_s, self.position_m, self.velocity_m_s


def checked_tracks(source, tracks, *, subset=False):
    """Verify the producer's binding. A single unbound curve cannot identify a population."""
    tracks = tuple(tracks)
    if any(type(t) is not SampledTrack or t.origin is None for t in tracks):
        raise ValueError("Producer did not bind track to birth population")
    if tracks:
        source.require_same_births(tracks[0].origin.source)
        for origin in {t.origin for t in tracks}:
            tracks[0].origin.require_same(origin)
    if subset:
        rows = source.rows_for(ids(t.particle_id for t in tracks), coverage="subset")
        particles, births = source.particle_id[rows], source.time_s[rows]
    else:
        particles, births = source.particle_id, source.time_s
    if len(tracks) != len(particles):
        raise ValueError("Incomplete track population")
    for track, pid, birth in zip(tracks, particles, births, strict=True):
        if track.particle_id != pid:
            raise ValueError("Track IDs differ from birth row order")
        if track.time_s[0] < birth:
            raise ValueError("Trajectory sample before birth")
    return tracks


@dataclass(frozen=True)
class PrefixCheck:
    """Fix the comparison before sampling. The actual trigger selects the required prefix."""

    source: ParticleRelease
    required_keys: tuple[tuple[int, float], ...]
    position_atol_m: float
    velocity_atol_m_s: float
    time_atol_s: float = 0.

    def __post_init__(self):
        source = self.source
        for name in ("position_atol_m", "velocity_atol_m_s", "time_atol_s"):
            value = real64(getattr(self, name))
            if value < 0:
                raise ValueError("Motion tolerances must be nonnegative")
            object.__setattr__(self, name, value)
        keys = tuple((id64(pid), real64(t)) for pid, t in self.required_keys)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Prespecify nonempty unique pre-trigger samples")
        rows = source.rows_for((pid for pid, _ in keys), coverage="events")
        if any(t < source.time_s[row] for (_, t), row in zip(keys, rows, strict=True)):
            raise ValueError("Prefix sample before birth")
        object.__setattr__(self, "required_keys", keys)

    def against(self, first, *, before_s, ends, after_s=None):
        before_s = real64(before_s)
        prior = self._stops(ends, before_s)
        required = {(pid, t) for pid, t in self.required_keys if t < before_s
                    and (pid not in prior or t <= prior[pid].stop_s)}
        left = _prefix(first, before_s)
        if not required or left.keys() != required:
            raise ValueError("Preflight samples differ from required nonempty common samples")
        if after_s is not None and not any(t > real64(after_s) for _, t in required):
            raise ValueError("Missing actual common samples after previous control")

        def compare(second, *, ends):
            later = self._stops(ends, before_s)
            if prior.keys() != later.keys():
                raise ValueError("Pre-control termination facts differ")
            for pid, end in prior.items():
                other = later[pid]
                if ((end.stop_s, end.outcome, end.boundary) != (other.stop_s, other.outcome, other.boundary)
                        or (end.last is None) != (other.last is None)):
                    raise ValueError("Pre-control termination facts differ")
                if end.last is not None:
                    self._compare_state(pid, end.last, other.last)
            right = _prefix(second, before_s)
            if left.keys() != right.keys():
                raise ValueError("Pre-pulse common sample coverage differs")
            for key, a in left.items():
                self._compare_state(key[0], a, right[key])

        return compare

    def _compare_state(self, pid, a, b):
        if (a.time_s != b.time_s
                or not np.allclose(a.position_m, b.position_m, rtol=0, atol=self.position_atol_m)
                or not np.allclose(a.velocity_m_s, b.velocity_m_s, rtol=0, atol=self.velocity_atol_m_s)):
            raise ValueError(f"Pre-pulse state mismatch for particle {pid} at {a.time_s}")

    def _stops(self, ends, before_s):
        if ends is None:
            raise ValueError("Missing pre-control termination evidence")
        ends = checked_ends(self.source, ends)
        prior = {}
        for pid, birth, end in zip(self.source.particle_id, self.source.time_s, ends, strict=True):
            if birth >= before_s:
                continue
            if (not end.complete or end.stop_s is None
                    or end.reason in (StopReason.SOLVER_FAILURE, StopReason.UNKNOWN)):
                raise ValueError("Insufficient pre-control termination or timing evidence")
            if end.stop_s < before_s:
                if end.reason in (StopReason.DURATION, StopReason.PLANE):
                    raise ValueError("Tracking window misses pre-control motion")
                prior[pid] = end
        return prior


def _prefix(samples, before_s):
    result = {}
    for pid, state in samples:
        if type(state) is not State:
            raise ValueError("Specify common State samples by particle ID")
        if state.time_s < before_s:
            key = id64(pid), state.time_s
            if key in result:
                raise ValueError("Duplicate ID and time in common prefix")
            result[key] = state
    return result
