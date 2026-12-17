"""Vacuum reference in the experiment frame. No native files or instrument definitions."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.integrate import DOP853
from scipy.optimize import brentq

from ...fields.electric import UniformField
from ...fields.multipole import MultipoleField
from ...fields.response import SampledField
from ...physics.quantities import array64, boolean, real64
from ..motion import SampledTrack
from ..observations import Observation
from .propagation import Crossings, cutoffs
from ..terminal import Attribution, BoundaryEvent, BoundaryKind, Loss, StopReason


@dataclass(frozen=True)
class FieldTrace:
    observation: Observation
    tracks: tuple[SampledTrack, ...] | None
    max_step_s: float


def _force(field, magnetic):
    if type(field) is MultipoleField:
        if magnetic:
            raise ValueError("多极电场没有指定磁场")
        # Analytic continuation is valid for trial steps when locating the bore.
        return lambda p, v, t: field.electric_v_m(p, t)
    if type(field) not in (SampledField, UniformField):
        raise ValueError("三维参考须使用匀强场、采样场或理想多极场")
    if type(field) is UniformField and field.value.electric_v_m is None:
        raise ValueError("须显式给定电场，纯磁场题请指定零电场")
    if magnetic and (type(field) is not UniformField or field.value.magnetic_t is None):
        raise ValueError("磁力积分需要显式磁场")
    if type(field) is UniformField and field.value.magnetic_t is not None and not magnetic:
        raise ValueError("已给定磁场，须显式启用磁力")

    def evaluate(p, v, t):
        sample = field.sample(p, t)
        electric = sample.electric_v_m
        if electric is None:
            raise ValueError(f"积分所需电场不可用 {sample.status}，t={t} s，位置 {p} m")
        return electric + np.cross(v, sample.magnetic_t) if magnetic else electric

    return evaluate


def _crossings(planes, dense, lo, hi, left, right):
    """Directed roots on one accepted step, open on the left and closed on the right."""
    for i, plane in enumerate(planes):
        n = np.asarray(plane.normal)
        a = (left[:3]-plane.center_m) @ n
        b = (right[:3]-plane.center_m) @ n
        if a == 0 or (b != 0 and np.signbit(a) == np.signbit(b)):
            continue
        dt = hi if b == 0 else brentq(lambda t: (dense(t)[:3]-plane.center_m) @ n, lo, hi, xtol=1e-30)
        y = right if dt == hi else dense(dt)
        if a*(y[3:] @ n) < 0:
            yield dt, i, y[:3]-((y[:3]-plane.center_m) @ n)*n, y[3:]


def _bore_exit(bore, state, birth):
    """The ideal multipole has no longitudinal force, even during switching."""
    z, vz = state[2], state[5]
    clearance = bore.clearance_m(state[:3])
    if not bore.z_min_m <= z <= bore.z_max_m or clearance < 0:
        raise ValueError("出生位置在多极场有效域之外")
    if clearance == 0:
        return birth, StopReason.APERTURE, None
    if not vz:
        return np.inf, None, None
    target = bore.z_max_m if vz > 0 else bore.z_min_m
    exit_s = birth + (target-z)/vz
    if target != z and exit_s <= birth:
        raise ArithmeticError("实验时钟分辨率不足以区分出生与离域")
    return exit_s, StopReason.DOMAIN_EXIT, target


def _advance(pid, state, birth, limit, breaks, force, qm, max_step, bore, events, times, samples):
    reason, z_end = StopReason.DURATION, None
    if bore is not None:
        exit_s, action, z = _bore_exit(bore, state, birth)
        if exit_s <= limit:
            limit, reason, z_end = exit_s, action, z

    start = birth
    switches = [b for b in breaks if birth < b < limit]
    for end in [*switches, limit]:
        if start == end:
            break
        # Both RK endpoint stages must use the left limit at a switch. The next
        # interval starts at the same time and position with the new drive.
        last = np.nextafter(end, start) if end in breaks else end

        def derivative(dt, y):
            return (*y[3:], *(qm * force(y[:3], y[3:], min(start+dt, last))))

        solver = DOP853(derivative, 0., state, end-start, first_step=min(max_step, end-start),
                        max_step=max_step, rtol=2e-11, atol=(1e-14,)*3+(1e-9,)*3)
        while solver.status == "running":
            previous = state
            error = solver.step()
            if solver.status == "failed":
                raise ArithmeticError(f"粒子 {pid} 数值追踪失败 {error}")
            lo, dt, state = solver.t_old, solver.t, solver.y
            aperture = bore is not None and bore.clearance_m(state[:3]) <= 0
            dense = solver.dense_output() if aperture or events.planes or times is not None else None
            if aperture:
                dt = brentq(lambda t: bore.clearance_m(dense(t)[:3]), lo, dt, xtol=1e-30)
                state = dense(dt)
            elif z_end is not None and end == limit and solver.status == "finished":
                state = state.copy()
                state[2] = z_end
            candidates = _crossings(events.planes, dense, lo, dt, previous, state)
            arrival = events.record(pid, start, candidates)
            if arrival is not None and (not aperture or arrival[0] < dt):
                dt, p, v = arrival
                state = np.concatenate((p, v))
                aperture = False
            t = end if dt == end-start else start+dt
            # A final fractional remainder can share the previous absolute
            # timestamp. Internal elapsed time must still advance.
            if dt <= lo or (t <= start+lo and (t != end or aperture or arrival is not None)):
                raise ArithmeticError("实验时钟分辨率不足以区分积分步")
            if times is not None:
                a, b = np.searchsorted(times, (start+lo, t), side="right")
                if b > a:
                    samples.append((times[a:b], dense(times[a:b]-start).T))
            if aperture or arrival is not None:
                return t, state, StopReason.APERTURE if aperture else StopReason.PLANE
        start = end
    return limit, state, reason


def trace_field(source, field, *, max_step_s, planes=(), stop_s=None, duration_s=None, stop_on=None,
                aperture_loss=False, magnetic=False, sample_times_s=None):
    """Integrate one release. Optional samples are absolute times keyed by particle ID."""
    max_step = real64(max_step_s)
    if max_step <= 0:
        raise ValueError("积分最大步长须为正")
    force = _force(field, boolean(magnetic))
    bore = field if type(field) is MultipoleField else None
    if boolean(aperture_loss) and bore is None:
        raise ValueError("只有显式多极孔径能指定孔径损失")
    limits = cutoffs(source, stop_s, duration_s)
    events = Crossings(planes, stop_on)
    tracks = []
    if sample_times_s is not None:
        if not isinstance(sample_times_s, Mapping):
            raise ValueError("采样时刻须按原粒子 ID 指定")
        source.rows_for(sample_times_s.keys(), coverage="complete")
    breaks = field.breaks_s
    qm = source.species.charge_to_mass_c_kg
    for pid, p, v, birth, limit in zip(source.particle_id, source.position_m, source.velocity_m_s,
                                      source.time_s, limits, strict=True):
        times = None if sample_times_s is None else array64(sample_times_s[pid])
        if times is not None and (times.ndim != 1 or np.any(np.diff(times) <= 0) or np.any(times < birth)):
            raise ValueError("采样须按粒子给出从出生起严格递增的实验时刻")
        initial = np.concatenate((p, v))
        samples = []
        t, y, reason = _advance(pid, initial, birth, limit, breaks, force, qm, max_step,
                                bore, events, times, samples)
        boundary = None
        if reason is StopReason.DOMAIN_EXIT:
            boundary = BoundaryEvent(t, BoundaryKind.OUTER, Attribution.DOMAIN,
                                     ("multipole", "z+" if v[2] > 0 else "z-"))
        loss = Loss.APERTURE if aperture_loss and reason is StopReason.APERTURE else None
        events.finish(pid, reason, t, y[:3], y[3:], boundary=boundary, loss=loss)
        if times is not None:
            stamps = np.concatenate(([birth], *(a for a, _ in samples)))
            states = np.vstack((initial, *(b for _, b in samples)))
            if stamps[-1] == t:
                states[-1] = y
            else:
                stamps = np.append(stamps, t)
                states = np.vstack((states, y))
            tracks.append(SampledTrack(stamps, states[:, :3], states[:, 3:], events.ends[-1]))
    method = "lorentz_dop853" if magnetic else "electric_dop853"
    return FieldTrace(events.observation(source, method), None if sample_times_s is None else tuple(tracks), max_step)
