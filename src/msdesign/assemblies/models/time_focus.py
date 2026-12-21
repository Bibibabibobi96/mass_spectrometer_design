"""First-order time sensitivity on a common ordered sequence of axial zones and turns."""

from bisect import bisect_left, bisect_right

import numpy as np

from ...analysis.sensitivity import central_slopes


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
