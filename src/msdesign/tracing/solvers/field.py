"""Nonrelativistic motion in prescribed fields, in the experiment frame."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby

import numpy as np
from scipy.integrate import DOP853

from ...fields.query import Field, local_branch, regions_of
from ...fields.samples import FieldStatus, GasSample
from ...geometry.intersections import polynomial_crossings
from ...geometry.material import entering, occupies
from ...geometry.shapes import ObservationPlane, boundary_distance_m, normal_at, normal_component
from ...physics.interfaces import potential_step, specular
from ...physics.kinematics import lorentz_per_charge
from ...physics.quantities import array64, boolean, real64
from ..boundaries import Limit, PotentialStep, Wall
from ..collisions import CollisionHistory, Collisions
from ..motion import MotionOrigin, SampledTrack
from ..observations import Observation
from ..snapshots import Snapshots
from ..terminal import Attribution, BoundaryEvent, BoundaryKind, Contact, Loss, State, StopReason
from .collisions import Clock, CollisionLog
from .propagation import Crossings, cutoffs, segment_snapshots


@dataclass(frozen=True, slots=True)
class _DenseStep:
    particle_id: int
    epoch_s: float
    start_s: float
    end: State
    curve: object

    @property
    def end_s(self):
        return self.end.time_s

    def _states(self, times):
        values = self.curve(times-self.epoch_s)[:6].T
        if times[0] == self.start_s:
            values[0] = self.curve(self.curve.t_old)[:6]
        if times[-1] == self.end_s:
            values[-1, :3], values[-1, 3:] = self.end.position_m, self.end.velocity_m_s
        return values[:, :3], values[:, 3:]


@dataclass(frozen=True)
class FieldTrace:
    observation: Observation
    tracks: tuple[SampledTrack, ...] | None
    max_step_s: float
    collisions: CollisionHistory | None = None
    _environment: tuple = ()
    contacts: tuple[Contact, ...] = ()
    _steps: tuple[_DenseStep, ...] | None = None

    @property
    def source(self):
        return self.observation.source

    def snapshots_at(self, time_s, *, velocity_side=None, max_gap_s=None):
        if self._steps is not None:
            return segment_snapshots(self.observation, self._steps, time_s, velocity_side,
                                     max_gap_s, "dense")
        if self.tracks is None:
            raise ValueError("No track to sample, cannot infer motion from final state")
        return Snapshots.from_tracks(self.source, self.tracks, time_s, velocity_side=velocity_side,
                                     max_gap_s=max_gap_s)


class FieldUnavailable(ValueError):
    """No conclusion about contact or loss follows from missing field coverage."""

    def __init__(self, pid, last, status, component):
        self.particle_id, self.last, self.status, self.component = pid, last, status, component
        super().__init__(f"Particle {pid} missing {component} with status {status}, last valid state {last}")

    def __reduce__(self):
        return type(self), (self.particle_id, self.last, self.status, self.component)


class _TrialFailed(Exception):
    pass


def _branches(fields, y, t, qm):
    """Choose one-sided force laws. No displacement or reset of the experiment clock."""
    p, v = y[:3], y[3:]

    def choose(towards):
        interfaces, cuts, samples = [], [], []
        for regions, component in zip(fields, ("electric field", "magnetic field", "gas"), strict=True):
            if not regions:
                samples.append(None)
                continue
            branch = local_branch(regions, p, towards)
            if isinstance(branch, FieldStatus):
                raise _TrialFailed(branch, component)
            sample, faces, partitions = branch
            interfaces.extend(faces)
            cuts.extend(partitions)
            samples.append(sample)
        return samples, tuple(dict.fromkeys(interfaces)), tuple(dict.fromkeys(cuts))

    initial = choose(v)
    for face in initial[1]:
        if not isinstance(face, ObservationPlane) or normal_component(v, face.normal) or boundary_distance_m(face, p):
            continue
        if not face.in_aperture(p):
            continue
        n = np.asarray(face.normal)
        a = qm*_force(*initial[0][:2], p, v, t) @ n
        for direction in (n, -n):
            try:
                other = choose(direction)
            except _TrialFailed:
                continue
            if np.sign(qm*_force(*other[0][:2], p, v, t) @ n) != np.sign(a):
                raise ValueError("Zero normal velocity with opposing forces at interface")
        if a:
            return choose(n if a > 0 else -n)
    return initial


def _force(electric, magnetic, p, v, t):
    e = electric(p, t) if electric is not None else None
    if e is not None and e.electric_v_m is None:
        raise _TrialFailed(FieldStatus.MISSING if e.status is FieldStatus.VALID else e.status, "electric field")
    if magnetic is None:
        return e.electric_v_m if e is not None else np.zeros(3)
    b = e if magnetic is electric else magnetic(p, t)
    if b.magnetic_t is None:
        raise _TrialFailed(FieldStatus.MISSING if b.status is FieldStatus.VALID else b.status, "magnetic field")
    return lorentz_per_charge(0. if e is None else e.electric_v_m, v, b.magnetic_t)


def _gas(sample, p, time_s):
    result = sample(p, time_s)
    if type(result) is not GasSample:
        raise TypeError("Gas query requires GasSample")
    if result.status is not FieldStatus.VALID:
        raise _TrialFailed(result.status, "gas")
    return result


def _event(pid, events, start, hits, interfaces, boundaries, resolution, previous, due):
    """Keep simultaneous incident observations. Never inspect a superseded continuation."""
    def time(hit):
        return hit[0]

    pending = None
    tolerance = None if due is None else max(resolution, 4*abs(np.spacing(start+due)))
    for dt, simultaneous in groupby(sorted(hits, key=time), key=time):
        if due is not None and dt > due+tolerance:
            break
        group = {face: (state, outward) for _, face, state, outward in simultaneous}
        inside = {face for face, (state, _) in group.items() if face.in_aperture(state[:3])}
        change = not inside.isdisjoint(interfaces)
        actions, limits = [], []
        for rule in boundaries:
            if rule.surface not in group:
                continue
            state, outward = group[rule.surface]
            applies = rule.surface in inside
            if isinstance(rule, Wall) and rule.outside_aperture:
                applies = not applies
            if not applies:
                continue
            if isinstance(rule, Wall) and rule.body and not entering(rule.body, state[:3], state[3:]):
                continue
            if isinstance(rule, Limit):
                if outward:
                    limits.append(rule)
            else:
                actions.append(rule)
        candidates = [(dt, k, group[f][0][:3], group[f][0][3:]) for k, f in enumerate(events.planes)
                      if f in inside]
        if not (actions or limits or change or candidates):
            continue
        if due is not None and not pending and abs(dt-due) <= tolerance:
            if actions or limits or change:
                raise ArithmeticError("Cannot resolve collision and boundary order")
            if dt > due:
                break
        if previous is not None and start+dt-previous <= max(resolution, 4*abs(np.spacing(previous))):
            raise ArithmeticError("Cannot resolve adjacent event order, refine accuracy")
        if pending:
            break
        previous = start+dt
        if len(actions) > 1 or len(limits) > 1:
            raise ValueError("Conflicting simultaneous boundary actions, specify physical model")
        stop = events.record(pid, start, candidates) is not None
        if actions or limits or change or stop:
            action = actions[0] if actions else None
            bound = limits[0] if limits else None
            face = (action or bound).surface if action or bound else next(f for f in group if f in inside)
            pending = dt, group[face][0], action, bound, stop
    return pending, previous


def _shorter_step(h, surfaces, state):
    # A straight-line estimate only chooses a trial size. The integrator must
    # still accept the whole step and the actual trajectory must meet the face.
    times = []
    for face in surfaces:
        if isinstance(face, ObservationPlane):
            vn = normal_component(state[3:6], face.normal)
            distance = boundary_distance_m(face, state[:3])
            if vn and distance:
                dt = -distance/vn
                if 0 < dt < h:
                    times.append(dt)
    return min(times)*(1-8*np.finfo(float).eps) if times else h/2


def _steps(pid, derivative, start, end, state, surfaces, cuts, max_step, precision, sample):
    """Yield only complete accepted segments, including all requested dense stages."""
    rtol, atol, _ = precision
    lo, span = 0., end-start
    solver = None
    h, retries = min(max_step, span), 0
    while lo < span:
        try:
            if solver is None:
                solver = DOP853(derivative, lo, state, span, first_step=h, max_step=max_step,
                                rtol=rtol, atol=atol)
            h = min(span-lo, solver.step_size or h, max_step)
            error = solver.step()
            if solver.status == "failed":
                last = State(start+lo, state[:3], state[3:6])
                raise ArithmeticError(f"Particle {pid} integration failed {error}, last valid state {last}")
            dense = solver.dense_output() if surfaces or sample else None
            path = dense if len(state) == 6 else lambda dt: dense(dt)[:6]

            def curve(u):
                y = path(u)
                return y[:3].T, y[3:].T

            hits = [(t, face, np.concatenate((p, v)), forward) for t, face, p, v, forward
                    in polynomial_crossings(surfaces, curve, lo, solver.t, degree=7)]
            cut = None
            if cuts and hits:
                cut = min((h for h in hits if h[1] in cuts and h[1].in_aperture(h[2][:3])),
                          key=lambda h: h[0], default=None)
                # A trial spanning a complete cell can miss every nonzero stage.
                # Reintegrate up to the first cut before consuming its rate integral.
                if cut and len(state) == 7 and solver.t-cut[0] > 8*abs(np.spacing(start+solver.t)):
                    h, solver = cut[0]-lo, None
                    continue
                if cut:
                    hits = [h for h in hits if h[0] <= cut[0]]
                # The first interval has one stencil validity pattern. No accepted
                # continuation may skip a thin patch of missing measurements.
                mid = (lo + min(hit[0] for hit in hits))/2
                derivative(mid, dense(mid))
        except _TrialFailed as error:
            retries += 1
            h = _shorter_step(h, surfaces, state) if retries == 1 else h/2
            if solver is None or retries > 48 or start+(lo+h) <= start+lo:
                raise FieldUnavailable(pid, State(start+lo, state[:3], state[3:6]), *error.args) from None
            solver = None
            continue
        yield lo, solver.t, solver.y, dense, path, hits, cut
        lo, state, retries = solver.t, solver.y, 0


def _advance(pid, state, birth, limit, breaks, fields, qm, max_step, precision, events, boundaries,
             times, samples, clock, boundary, contacts, retained):
    previous = None
    start = birth
    for end in [*(t for t in breaks if birth < t < limit), limit]:
        while start < end:
            try:
                (electric, magnetic, gas), interfaces, cuts = _branches(fields, state, start, qm)
            except _TrialFailed as error:
                raise FieldUnavailable(pid, State(start, state[:3], state[3:]), *error.args) from None
            surfaces = tuple(dict.fromkeys((*interfaces, *cuts, *events.planes, *(b.surface for b in boundaries))))
            last = np.nextafter(end, start) if end in breaks else end

            def derivative(dt, y):
                time = min(start+dt, last)
                p, v = y[:3], y[3:6]
                dy = (*v, *(qm*_force(electric, magnetic, p, v, time)))
                if clock is None:
                    return dy
                return (*dy, clock.rate(_gas(gas, p, time).gases, v))

            initial = state if clock is None else np.append(state, 0.)
            steps = _steps(pid, derivative, start, end, initial, surfaces, cuts,
                           max_step, precision, times is not None or clock is not None or retained is not None)
            for lo, hi, y, curve, dense, hits, cut in steps:
                due = None if clock is None else clock.crossing(lo, hi, y[6], curve)
                # Stencil changes restart integration, but have no physical action
                # or priority over a simultaneous collision, wall or observation.
                if cut and due is not None and due > cut[0]:
                    due = None
                hit, previous = _event(pid, events, start, hits, interfaces, boundaries, precision[2], previous, due)
                if due is not None and not hit:
                    hit = due, dense(due), clock, None, False
                    previous = start+due
                elif cut and not hit:
                    hit = cut[0], cut[2], None, None, False
                dt, state, rule, bound, stop = hit or (hi, y[:6], None, None, False)
                if clock is not None and rule is not clock and (hit or hi == end-start):
                    clock.remaining -= curve(dt)[6] if hit else y[6]
                t = end if dt == end-start else start+dt
                if dt <= lo or (t <= start+lo and (t != end or hit)):
                    raise ArithmeticError("Clock cannot resolve integration steps")
                if retained is not None and t > start+lo:
                    retained.append(_DenseStep(int(pid), start, start+lo, State(t, state[:3], state[3:]), curve))
                if times is not None:
                    a, b = np.searchsorted(times, (start+lo, t), side="right")
                    if b > a:
                        samples.extend(zip(times[a:b], dense(times[a:b]-start).T, strict=True))
                if hit is None:
                    continue
                if clock is not None and rule is clock:
                    after = clock.interact(_gas(gas, state[:3], min(t, last)), t, state)
                    if after is None:
                        return t, state, StopReason.REACTION, None, boundary
                elif isinstance(rule, Wall):
                    reflected = rule.action == "reflect"
                    boundary = BoundaryEvent(t, rule.kind, Attribution.MODEL, rule.target, reflected)
                    n = normal_at(rule.surface, state[:3])
                    if rule.body and n @ state[3:] > 0:
                        n = -n  # The wall is the inside of a cut.
                    contacts.append(Contact(pid, boundary, State(t, state[:3], state[3:]),
                                            rule.surface.key, n, rule.action))
                    if not reflected:
                        loss = Loss.ABSORBED if rule.action == "absorb" else None
                        return t, state, StopReason.CONTACT, loss, boundary
                    after = specular(state[3:], n)
                elif isinstance(rule, PotentialStep):
                    after = potential_step(state[3:], rule.surface.normal, qm, rule.delta_v)
                else:
                    after = state[3:]
                if not np.array_equal(after, state[3:]):
                    before = state
                    state = np.concatenate((state[:3], after))
                    if times is not None:
                        if samples[-1][0] == t:
                            samples.pop()
                        samples.extend(((t, before), (t, state)))
                if bound and not isinstance(rule, Wall):
                    if bound.reason is StopReason.DOMAIN_EXIT:
                        boundary = BoundaryEvent(t, BoundaryKind.OUTER, Attribution.DOMAIN, bound.surface.key)
                    return t, state, bound.reason, bound.loss, boundary
                if stop:
                    return t, state, StopReason.PLANE, None, boundary
                start = t
                break
            else:
                start = end
    return limit, state, StopReason.DURATION, None, boundary


def trace_field(source, field: Field | None = None, *, magnetic_field: Field | None = None,
                max_step_s, planes=(), boundaries=(), stop_s=None, duration_s=None, stop_on=None,
                sample_times_s=None, retain_dense=False, trial=None, rtol=2e-11, position_atol_m=1e-14, velocity_atol_m_s=1e-9,
                event_resolution_s=0., collisions: Collisions | None = None, resume=None, max_products=None):
    """Pass the electric and/or magnetic providers explicitly. Times are absolute per particle."""
    max_step, rtol = real64(max_step_s), real64(rtol)
    atol = (real64(position_atol_m),)*3 + (real64(velocity_atol_m_s),)*3
    if collisions is not None:
        if type(collisions) is not Collisions:
            raise TypeError("Specify explicit Collisions conditions")
        atol += (1e-12,)
    precision = rtol, atol, real64(event_resolution_s)
    if min(max_step, rtol, *atol) <= 0 or precision[2] < 0:
        raise ValueError("Positive steps and tolerances and nonnegative event resolution required")
    if collisions is None and max_products is not None:
        raise ValueError("Product limit requires collisions")
    if field is None and magnetic_field is None and collisions is None:
        raise ValueError("Specify electric field, magnetic field or gas collisions")
    electric = () if field is None else regions_of(field)
    magnetic = () if magnetic_field is None else (electric if field is magnetic_field else regions_of(magnetic_field))
    gas = None if collisions is None else collisions.gas
    fields = electric, magnetic, (() if gas is None else regions_of(gas))
    breaks = sorted({real64(t) for f in (field, magnetic_field, gas) if f is not None for t in f.breaks_s})
    boundaries = tuple(boundaries)
    if any(not isinstance(b, (Wall, Limit, PotentialStep)) for b in boundaries):
        raise ValueError("Specify independent boundary interaction or stop")
    solids = tuple(dict.fromkeys(b.body for b in boundaries if isinstance(b, Wall) and b.body))
    limits = cutoffs(source, stop_s, duration_s)
    events = Crossings(planes, stop_on)
    log = None if collisions is None else CollisionLog(collisions, source, max_products)
    environment = (field, magnetic_field, boundaries) if log else ()
    if resume is not None:
        if (not log or not resume.collisions or resume.collisions.conditions != collisions
                or any(x is not y for x, y in zip(environment[:2], resume._environment[:2], strict=True))
                or boundaries != resume._environment[2]
                or events.planes or resume.observation.planes or stop_s is None
                or any(e.reason is not StopReason.DURATION for e in resume.observation.ends)):
            raise ValueError("Continuation requires identical fields, boundaries and collisions, no planes and all particles reaching cutoff")
        source.require_same_births(resume.observation.source)
        source.require_same_births(resume.collisions.source)
        if resume.collisions.pending.keys() != set(source.particle_id):
            raise ValueError("Missing pending collisions for continuation")
    tracks, contacts = [], []
    retained = [] if boolean(retain_dense) else None
    origin = MotionOrigin(source, trial)
    if sample_times_s is not None:
        if not isinstance(sample_times_s, Mapping):
            raise ValueError("Specify sampling times by original particle ID")
        source.rows_for(sample_times_s.keys(), coverage="complete")
    qm = source.species.charge_to_mass_c_kg
    rows = zip(source.particle_id, source.position_m, source.velocity_m_s, source.time_s, limits, strict=True)
    for i, (pid, p, v, birth, limit) in enumerate(rows):
        pending = boundary = None
        if resume is not None:
            last = resume.observation.ends[i].last
            birth, p, v = last.time_s, last.position_m, last.velocity_m_s
            if limit <= birth:
                raise ValueError("Continuation cutoff must follow last endpoint")
            pending = resume.collisions.pending[pid]
            boundary = resume.observation.ends[i].boundary
        clock = Clock(log, pid, pending) if log else None
        times = None if sample_times_s is None else array64(sample_times_s[pid])
        if times is not None and (times.ndim != 1 or np.any(np.diff(times) <= 0) or np.any(times < birth)):
            raise ValueError("Specify increasing per-particle experiment times from birth")
        initial = np.concatenate((p, v))
        for body in solids:
            if occupies(body, p, v):
                raise ValueError(f"Particle {pid} starts in or enters material, specify surface birth conditions for {body.name}")
        samples = [(birth, initial)]
        t, y, reason, loss, boundary = _advance(pid, initial, birth, limit, breaks, fields,
                                              qm, max_step, precision, events, boundaries, times, samples,
                                              clock, boundary, contacts, retained)
        if clock is not None and reason is StopReason.DURATION:
            log.pending[int(pid)] = clock.number, clock.remaining
        events.finish(pid, reason, t, y[:3], y[3:], boundary=boundary, loss=loss)
        if times is not None:
            if samples[-1][0] == t:
                samples.pop()
            samples.append((t, y))
            stamps, states = zip(*samples, strict=True)
            data = np.asarray(states)
            tracks.append(SampledTrack(stamps, data[:, :3], data[:, 3:], events.ends[-1], origin=origin))
    method = "electric" if not magnetic else ("lorentz" if electric else "magnetic")
    if log is not None:
        method = (method if electric or magnetic else "free") + "_gas"
    return FieldTrace(events.observation(source, method=method+"_dop853_v3", origin=origin),
                      None if sample_times_s is None else tuple(tracks), max_step,
                      log.result() if log else None, environment, tuple(contacts),
                      None if retained is None else tuple(retained))
