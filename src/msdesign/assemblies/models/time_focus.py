"""First-order time sensitivity on a common ordered sequence of axial zones and turns."""

from bisect import bisect_left, bisect_right

import numpy as np

from ...analysis.motion.history import require_same_path
from ...analysis.sensitivity import central_slopes
from ...physics.quantities import array64


REFLECTION_METRICS = ("time_compensation", "energy_response", "effective_focus")


def arrival_branch(trace, arrivals):
    accepted = dict(zip(arrivals.particle_id.tolist(), arrivals.time_s.tolist(), strict=True))
    if len(accepted) != len(arrivals.particle_id):
        raise ValueError("Repeated particle crossing prevents arrival slope calculation")
    breaks = trace.field.breaks_s
    def phase(t):
        return bisect_left(breaks, t), bisect_right(breaks, t)

    branches = {pid: ([], [], phase(t)) for pid, t in accepted.items()}
    for segment in trace.segments:
        pid = segment.particle_id
        if pid in accepted and segment.start_s < accepted[pid]:
            branches[pid][0].append((segment.zone, phase(segment.start_s)))
    for turn in trace.turns:
        pid = turn.particle_id
        if pid in accepted and turn.state.time_s < accepted[pid]:
            branches[pid][1].append((turn.zone, phase(turn.state.time_s)))
    return accepted, branches


def compare_branches(by_scale, original_ids, *, step, variable, unit):
    """Use only the original IDs present on the same branch at both perturbation scales."""
    common_ids = set(original_ids).intersection(*(accepted for accepted, _ in by_scale))
    base, minus, plus, half_minus, half_plus = by_scale
    stable = sorted(pid for pid in common_ids if all(branches[pid] == base[1][pid]
                                                    for _, branches in by_scale))
    def column(run):
        return np.array([run[0][pid] for pid in stable], dtype=np.float64)[:, None]

    slopes = central_slopes(steps=[step], minus=column(minus), plus=column(plus),
                            half_minus=column(half_minus), half_plus=column(half_plus))
    return {"variable": variable, "derivative_unit": unit,
            "common_ids": sorted(common_ids), "stable_ids": stable,
            "changed_branch_ids": sorted(common_ids.difference(stable)),
            "arrivals_per_run": [len(arrivals) for arrivals, _ in by_scale],
            "unobserved_ids_per_run": [sorted(original_ids - arrivals.keys()) for arrivals, _ in by_scale],
            "coarse": dict(zip(stable, slopes.coarse[:, 0].tolist(), strict=True)),
            "fine": dict(zip(stable, slopes.fine[:, 0].tolist(), strict=True))}


def control_slopes(baseline, probes, *, steps, plane, direction, crossing):
    """Fixed geometry and switch times. Probe tuples are (-h, +h, -h/2, +h/2) per control.

    Return the selected arrival response in baseline birth order. A lost or changed
    branch invalidates this full-population derivative, even at only one step.
    """
    h = array64(steps)
    arms = tuple(tuple(group) for group in probes)
    if h.shape != (len(arms),) or not arms or any(len(group) != 4 for group in arms) or crossing is None:
        raise ValueError("Require one four-probe group per axis and a unique crossing")
    traces = [baseline, *(t for group in arms for t in group)]
    require_same_path(trace.observation for trace in traces)
    ids = baseline.observation.source.particle_id

    def observe(trace):
        if (trace.observation.method != baseline.observation.method
                or not np.array_equal(trace.field.edges_m, baseline.field.edges_m)
                or trace.field.breaks_s != baseline.field.breaks_s):
            raise ValueError("Match method, axial zones and switch times")
        selected = trace.observation.select(plane=plane, direction=direction, crossing=crossing)
        return arrival_branch(trace, selected)

    accepted, branch = observe(baseline)
    if len(accepted) != len(ids):
        raise ValueError("Need one baseline arrival per particle")

    def matrix(group):
        columns = []
        for trace in group:
            times, current = observe(trace)
            if branch != current:
                raise ValueError("Turn, event or switch branch changed under perturbation")
            columns.append([times[pid] for pid in ids])
        return np.column_stack(columns)

    minus, plus, half_minus, half_plus = map(matrix, zip(*arms, strict=True))
    return central_slopes(steps=h, minus=minus, plus=plus, half_minus=half_minus, half_plus=half_plus)
