"""Use one original release for the two-pass RF–IP–MR observation contract."""

import json

import numpy as np

from msdesign.analysis.beam import ordered_arrivals
from msdesign.assemblies.rf_multipole__ion_processor__multi_reflection_tof import IP_COMPATIBLE_FRAME
from msdesign.components.ion_processor import occupancy_trigger
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.quantities import array64, immutable
from msdesign.tracing.motion import prepare_prefix_check
from msdesign.tracing.snapshots import PositionSnapshots
from msdesign.tracing.terminal import State


def automatic(source, trace, *, candidate_times_s, window_s, in_capture_region, selections,
              position_atol_m, velocity_atol_m_s, required_prefix_keys):
    """Run a supplied tracker on the original release in both calls.

    The tracker provides complete occupancy at agreed candidate times, plus
    states sampled on the same prefix grid and complete interface observations.
    """
    times = immutable(array64(candidate_times_s))
    if times.ndim != 1 or not times.size or np.any(np.diff(times) <= 0):
        raise ValueError("须在预飞前指定严格递增的候选时刻")
    preflight = trace(source, quench_s=None)
    source.require_same_births(preflight["source"])
    grid = preflight["occupancy"]
    source.require_same_births(grid.source)
    if not np.array_equal(grid.time_s, times):
        raise ValueError("预飞采样未覆盖指定的完整候选时刻")
    trigger, count, weight = occupancy_trigger(
        grid, window_s=window_s, capture_mask=in_capture_region(grid.position_m))
    result = {"source_count": len(source.particle_id), "trigger_s": trigger,
              "occupancy_count": count.tolist(), "occupancy_weight": weight.tolist(),
              "interfaces": None}
    if trigger is None:
        return result
    compare = prepare_prefix_check(source, preflight["prefix"], before_s=trigger,
                                   position_atol_m=position_atol_m, velocity_atol_m_s=velocity_atol_m_s,
                                   required_keys=required_prefix_keys)
    formal = trace(source, quench_s=trigger)
    source.require_same_births(formal["source"])
    compare(formal["prefix"])
    selections = tuple(selections)
    if selections:
        stages = ordered_arrivals(source, formal["observation"], (dict(crossing=1, **s) for s in selections))
        result["interfaces"] = [dict(plane=s.plane, direction=s.direction, crossing=s.crossing,
                                     population=s.population._asdict(), entered=s.entered._asdict(),
                                     arrived=s.arrived._asdict(), cumulative_fraction=s.cumulative_fraction,
                                     conditional_fraction=s.conditional_fraction) for s in stages]
    return result


def offline_example(*, window_s=(1e-6, 3e-6), capture_axial_m=(0.13, 0.21)):
    start, end = capture_axial_m
    if not np.isfinite([start, end]).all() or start >= end:
        raise ValueError("局部捕获窗口须为递增有限区间")
    # A boundary counterexample: two admitted particles and one late birth.
    # The fixture has no RF/IP/MR fields and establishes occupancy logic only.
    source = ParticleRelease(ion(524, 1), [24, 64, 80], [1, 3, 5], [0, 0, 4e-6],
                             np.zeros((3, 3)), np.zeros((3, 3)))
    local = np.full((3, 3, 3), np.nan)
    local[:, :2] = [0., 0., 0.]
    local[0, 0] = [0.17, 0, 0]
    local[1:3, 1] = [0.17, 0, 0]
    world = IP_COMPATIBLE_FRAME.position(local, allow_absent=True)
    restored = IP_COMPATIBLE_FRAME.local_position(world, allow_absent=True)
    if not np.allclose(local, restored, equal_nan=True):
        raise RuntimeError("IP 兼容坐标往返失败")
    axes = IP_COMPATIBLE_FRAME.vector(np.eye(3))
    np.testing.assert_array_equal(axes, [[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    prefix = [(24, State(1e-6, world[0, 0], np.zeros(3)))]
    times = (1e-6, 2e-6, 3e-6)

    def trace(release, *, quench_s):
        if release is not source:
            raise RuntimeError("正式追踪替换了原始释放")
        return {"source": release, "occupancy": PositionSnapshots(release, times, release.particle_id, restored),
                "prefix": prefix}

    result = automatic(source, trace, candidate_times_s=times, window_s=window_s,
                       in_capture_region=lambda p: (start < p[..., 0]) & (p[..., 0] < end),
                       selections=(),
                       position_atol_m=0, velocity_atol_m_s=0, required_prefix_keys=[(24, 1e-6)])
    result["measurement"] = "offline occupancy and pose fixture"
    result["qualification_pending"] = ["actual interface alignment and field coverage", "continuous transport"]
    return result


if __name__ == "__main__":
    print(json.dumps(offline_example(), indent=2))
