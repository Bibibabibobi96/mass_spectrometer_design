"""Motion diagnostics on observed states. Values are in the experiment frame and clock."""

from typing import NamedTuple

import numpy as np

from ..physics.quantities import array64, immutable, real64
from ..tracing.motion import SampledTrack, checked_tracks, gap_exceeded
from .comparison import same_contact
from .field_quality import lorentz_force_n
from .sensitivity import factor_effects, implicit_slope


def _pair(reference, candidate):
    if reference.particle_id != candidate.particle_id:
        raise ValueError("Compare the same particle")
    births = []
    for track in (reference, candidate):
        if track.origin is None:
            raise ValueError("Missing motion origin")
        source = track.origin.source
        checked_tracks(source, (track,), subset=True)
        births.append(source.batch([track.particle_id]))
    births[0].require_same_births(births[1])


def common_intervals(reference, candidate, *, max_gap_s):
    """Positive-duration intersections only. A jump ends one interval and starts another."""
    _pair(reference, candidate)
    a, b = reference.time_s, candidate.time_s
    left, right = reference.segments(max_gap_s), candidate.segments(max_gap_s)
    i = j = 0
    spans = []
    while i < len(left) and j < len(right):
        x, y = left[i]
        u, v = right[j]
        start, stop = max(a[x], b[u]), min(a[y-1], b[v-1])
        if start < stop:
            spans.append((start, stop))
        if a[y-1] <= b[v-1]:
            i += 1
        if b[v-1] <= a[y-1]:
            j += 1
    return tuple(spans)


class MotionDifference(NamedTuple):
    reference: SampledTrack
    candidate: SampledTrack
    time_s: np.ndarray
    side: str
    method: str
    max_gap_s: float | None
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    # Rows of the two source histories, -1 for interpolation, -2 for unavailable.
    reference_rows: np.ndarray
    candidate_rows: np.ndarray


def _clock(time_s):
    t = array64(time_s)
    if t.ndim != 1 or not t.size or np.any(np.diff(t) <= 0):
        raise ValueError("Use increasing experiment times")
    return t


def compare_motion(reference, candidate, *, time_s, side, max_gap_s=None, method="linear"):
    """Candidate minus reference for one birth. Keep all requested instants, including holes."""
    _pair(reference, candidate)
    t = _clock(time_s)

    def sample(track):
        p, v = track.states_at(t, side=side, max_gap_s=max_gap_s, method=method)
        times = track.time_s
        rows = times.searchsorted(t) if side == "before" else times.searchsorted(t, "right")-1
        exact = times[np.clip(rows, 0, len(times)-1)] == t
        return p, v, immutable(np.where(exact, rows, np.where(np.isnan(p[:, 0]), -2, -1)))

    x, u, a = sample(reference)
    y, v, b = sample(candidate)
    return MotionDifference(reference, candidate, immutable(t), side,
                            "recorded" if max_gap_s is None else method, max_gap_s,
                            immutable(y-x), immutable(v-u), a, b)


class Departure(NamedTuple):
    """Sample indices. A first observation after missing evidence is only an upper time bound."""
    observed: int | None
    resolved: int | None
    exceeded: int | None
    confirmed: int | None
    previous_within: int | None
    first_missing: int | None
    last_common: tuple[int, int] | None
    excursions: tuple[tuple[int, int], ...]


def first_departure(difference, *, limit=None, error=None):
    """Scalar absolute or vector Euclidean distance. Bounds are external, never inferred."""
    d = array64(difference, allow_missing=True)
    if d.ndim == 2:
        d = np.linalg.norm(d, axis=1)
    if d.ndim != 1 or not d.size:
        raise ValueError("Expected one ordered scalar or vector series")
    d = abs(d)

    def first(mask):
        return int(np.argmax(mask)) if np.any(mask) else None

    missing = np.isnan(d)
    valid = np.flatnonzero(~missing)
    last = None
    if valid.size:
        end = int(valid[-1])+1
        last = (int(np.flatnonzero(missing[:end])[-1]+1) if missing[:end].any() else 0, end)
    bound = None if error is None else array64(error)
    limit = None if limit is None else real64(limit)
    if (bound is not None and (bound.shape not in ((), d.shape) or np.any(bound < 0))
            or limit is not None and limit < 0):
        raise ValueError("Require nonnegative tolerance and aligned absolute error bounds")
    spans = ()
    if limit is not None:
        edges = np.flatnonzero(np.diff(d > limit, prepend=False, append=False))
        spans = tuple(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))
    exceeded = spans[0][0] if spans else None
    prior = exceeded-1 if exceeded and not missing[exceeded-1] else None
    return Departure(first(d > 0), None if bound is None else first(d > bound), exceeded,
                     None if bound is None or limit is None else first(d-bound > limit),
                     prior, first(missing), last, spans)


class EventShift(NamedTuple):
    time_s: float
    simultaneous_m: np.ndarray
    timing_m: np.ndarray

    @property
    def total_m(self):
        return self.simultaneous_m + self.timing_m


def event_shift(reference, candidate, *, reference_s, candidate_s, max_gap_s, method="linear"):
    """Matched event on a common branch. Evaluate only up to each event, never past a stop."""
    _pair(reference, candidate)
    a, b = real64(reference_s), real64(candidate_s)
    x_end, y_end = reference.end, candidate.end
    if (a == x_end.stop_s and b == y_end.stop_s
            and (x_end.boundary or y_end.boundary) and not same_contact(x_end, y_end)):
        raise ValueError("Different or unresolved contact branches")
    early, late = min(a, b), max(a, b)
    later = candidate if a <= b else reference
    t = later.time_s
    lo = max(0, t.searchsorted(early, "right")-1)
    hi = t.searchsorted(late)
    span = t[lo:hi+1]
    if (not x_end.complete or not y_end.complete or np.any(np.diff(span) == 0)
            or np.any(gap_exceeded(span[:-1], span[1:], max_gap_s))):
        raise ValueError("Event shift crosses an action or recording gap")
    options = dict(max_gap_s=max_gap_s, method=method)
    x, y = (track.positions_at([early], **options)[0] for track in (reference, candidate))
    z = later.positions_at([late], **options)[0]
    if not np.isfinite([x, y, z]).all():
        raise ValueError("Missing common interval before event")
    return EventShift(b-a, immutable(y-x), immutable(z-y if b >= a else x-z))


def _at_states(field, time_s, position_m):
    if not np.array_equal(field.positions_m, position_m) or not np.array_equal(
            np.broadcast_to(field.time_s, time_s.shape), time_s):
        raise ValueError("Field samples do not correspond to the requested states")


def force_on_track(track, *, electric, magnetic, charge_c, rows=None):
    """Evaluate only directly associated rows. Re-query independent fields at these states first."""
    if track.origin and real64(charge_c) != track.origin.source.species.charge_c:
        raise ValueError("Charge differs from the original particle")
    if rows is None:
        rows = slice(None)
    else:
        rows = np.asarray(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
                or np.any(rows[1:] <= rows[:-1]) or rows[0] < 0 or rows[-1] >= len(track.time_s)):
            raise ValueError("Use increasing original motion row indices")
    t, p = track.time_s[rows], track.position_m[rows]
    for field in (electric, magnetic):
        if field is None:
            continue
        _at_states(field, t, p)
        if field.source == "integration" or field.sample_key is not None:
            key = track.origin and track.origin.sample_key(track.particle_id)
            if not key or field.sample_key != key:
                raise ValueError("Native evaluations need the matching motion trial and particle")
            if track.has_jumps and len(t) != len(track.time_s):
                full = track.time_s.searchsorted(t, "right")-track.time_s.searchsorted(t)
                if np.any(full != t.searchsorted(t, "right")-t.searchsorted(t)):
                    raise ValueError("Keep both ordered rows of each selected native interaction")
    return lorentz_force_n(electric, magnetic, velocity_m_s=track.velocity_m_s[rows], charge_c=charge_c)


def force_effects(reference, candidate, *, aa, ba, ab, bb, time_s=None, max_gap_s=None, method="linear"):
    """Re-evaluated (electric, magnetic) pairs indexed by field then track. No solver calls."""
    _pair(reference, candidate)
    if time_s is None:
        if not np.array_equal(reference.time_s, candidate.time_s):
            raise ValueError("Specify a common clock for different sampling grids")
        time_s = reference.time_s
    t = _clock(time_s)
    for arm, other in ((aa, ab), (ba, bb)):
        for x, y in zip(arm, other, strict=True):
            if ((x is None) != (y is None) or x is not None
                    and (x.condition, x.source, x.side) != (y.condition, y.source, y.side)):
                raise ValueError("Keep each field condition and evaluation stage fixed across states")

    def forces(track, pairs):
        p, v = track.states_at(t, side="before", max_gap_s=max_gap_s, method=method)
        if track.has_jumps and np.any(np.isin(t, track.time_s[1:][np.diff(track.time_s) == 0])):
            raise ValueError("Separate instantaneous actions from smooth force comparisons")
        for electric, magnetic in pairs:
            for field in (electric, magnetic):
                if field is None:
                    continue
                if field.source == "integration" or field.sample_key is not None:
                    raise ValueError("Use independently evaluated fields on both paths")
                _at_states(field, t, p)
            yield lorentz_force_n(electric, magnetic, velocity_m_s=v,
                                  charge_c=track.origin.source.species.charge_c)

    baseline, first = forces(reference, (aa, ba))
    second, both = forces(candidate, (ab, bb))
    return factor_effects(baseline=baseline, first=first, second=second, both=both)


class EventResponse(NamedTuple):
    time_s: np.ndarray
    at_event: np.ndarray

    def after_switch(self, outgoing_rate):
        """Return to the reference clock after an identity reset only."""
        rate = array64(outgoing_rate)
        if rate.shape != (len(self.at_event),):
            raise ValueError("Align outgoing rates with the continuous state")
        return self.at_event - rate[:, None]*self.time_s


def event_response(simultaneous, incoming_rate, *, event_change, event_rate, rate_error=0.):
    """Linearize one transverse zero. event_change includes boundary motion at fixed time.

    For a turn use the signed velocity and acceleration, for a crossing use
    signed distance and relative normal speed. Never re-correct measured visits.
    """
    a, f, g = map(array64, (simultaneous, incoming_rate, event_change))
    if a.ndim != 2 or not a.size or a.shape != (f.size, g.size) or f.ndim != 1 or g.ndim != 1:
        raise ValueError("One event variation per input and one rate per state")
    dt = implicit_slope(derivative_x=event_rate, derivative_p=g, derivative_x_error=rate_error)
    return EventResponse(immutable(dt), immutable(a+f[:, None]*dt))


def _sum_steps(increments):
    return immutable(np.vstack((np.zeros(increments.shape[1]), np.cumsum(increments, axis=0))))


def propagated_force(time_s, direct_force_n, velocity_response, *, mass_kg, max_gap_s):
    """Cumulative contribution to fixed target outputs from same-state force differences.

    Each kernel maps a local velocity impulse to the same final observable.
    Split at jumps and unresolved gaps. Do not feed back actual trajectory force differences.
    """
    t, f, kernel = map(array64, (time_s, direct_force_n, velocity_response))
    mass = real64(mass_kg)
    if (mass <= 0 or t.ndim != 1 or len(t) < 2 or f.shape != (len(t), 3)
            or kernel.ndim != 3 or kernel.shape[::2] != f.shape or not kernel.size
            or np.any(np.diff(t) <= 0) or np.any(gap_exceeded(t[:-1], t[1:], max_gap_s))):
        raise ValueError("Align continuous force samples and downstream response at each time")
    integrand = np.einsum("toi,ti->to", kernel, f/mass)
    return _sum_steps(np.diff(t)[:, None]*(integrand[:-1]+integrand[1:])*.5)


def integrate_impulse(time_s, force_n, *, max_gap_s):
    """Continuous impulse from aligned force samples alone. Simultaneous rows add no duration."""
    t, f = array64(time_s), array64(force_n)
    if (t.ndim != 1 or len(t) < 2 or f.shape != (len(t), 3) or np.any(t[1:] < t[:-1])
            or np.any(gap_exceeded(t[:-1], t[1:], max_gap_s))):
        raise ValueError("Unresolved interval or missing force samples")
    return _sum_steps(np.diff(t)[:, None]*(f[:-1]+f[1:])*.5)


class MotionBalance(NamedTuple):
    impulse_n_s: np.ndarray
    discrete_n_s: np.ndarray
    momentum_residual_n_s: np.ndarray
    ballistic_m: np.ndarray
    force_m: np.ndarray
    discrete_m: np.ndarray
    position_residual_m: np.ndarray


def motion_balance(time_s, position_m, velocity_m_s, force_n, *, mass_kg, max_gap_s,
                   jumps_n_s=None):
    """Fixed mass, lab frame. Also valid on same-clock differences with matched actions.

    Force varies linearly within each resolved step. Each instantaneous impulse
    needs an explicit before/after pair and independent N s input, in time order.
    """
    t, x, v, f = map(array64, (time_s, position_m, velocity_m_s, force_n))
    mass = real64(mass_kg)
    if (mass <= 0 or t.ndim != 1 or len(t) < 2 or x.shape != (len(t), 3)
            or f.shape != x.shape or v.shape != x.shape):
        raise ValueError("Align position, velocity and force vectors at fixed positive mass")
    h = np.diff(t)[:, None]
    actions = h[:, 0] == 0
    if np.any(actions[:-1] & actions[1:]) or np.any(x[:-1][actions] != x[1:][actions]):
        raise ValueError("Invalid instantaneous action")
    jumps = np.empty((0, 3)) if jumps_n_s is None else array64(jumps_n_s)
    if jumps.shape != (actions.sum(), 3):
        raise ValueError("Supply one discrete impulse per simultaneous pair")
    impulse = integrate_impulse(t, f, max_gap_s=max_gap_s)
    steps = np.zeros_like(f[:-1])
    steps[actions] = jumps
    discrete = _sum_steps(steps)
    # Integrate the linear force twice, retaining the exact within-step time moment.
    driven = _sum_steps(h*(impulse[:-1]+h*(2*f[:-1]+f[1:])/6)/mass)
    kicked = _sum_steps(h*discrete[:-1]/mass)
    free = immutable(v[0]*(t-t[0])[:, None])
    return MotionBalance(impulse, discrete, immutable(mass*(v-v[0])-impulse-discrete),
                         free, driven, kicked, immutable(x-x[0]-free-driven-kicked))


def local_increments(vectors, frames):
    """Exact midpoint product rule. Separate lab vector change from basis rotation per interval."""
    p = array64(vectors)
    rotations = array64([frame.rotation for frame in frames])
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or rotations.shape != (len(p), 3, 3):
        raise ValueError("One local frame for each lab vector")
    motion = np.einsum("ni,nij->nj", np.diff(p, axis=0), (rotations[:-1]+rotations[1:])*.5)
    rotation = np.einsum("ni,nij->nj", (p[:-1]+p[1:])*.5, np.diff(rotations, axis=0))
    return immutable(motion), immutable(rotation)
