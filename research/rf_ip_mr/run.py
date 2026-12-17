"""Use one original release for the two-pass RF–IP–MR observation contract."""

import json

import numpy as np

from msdesign.assemblies.rf_multipole__ion_processor__multi_reflection_tof import (
    IP_COMPATIBLE_FRAME,
    ordered_arrivals,
    prepare_prefix_check,
)
from msdesign.components.ion_processor import occupancy_trigger
from msdesign.particles import ParticleRelease
from msdesign.physics.quantities import boolean
from msdesign.physics import ion


def automatic(source, trace, *, window_s, in_capture_region, selections,
              position_atol_m, velocity_atol_m_s, required_prefix_keys):
    """Run a supplied tracker on the original release in both calls.

    The tracker provides complete occupancy at agreed candidate times, plus
    states sampled on the same prefix grid and complete interface observations.
    """
    preflight = trace(source, quench_s=None)
    source.require_same_births(preflight["source"])
    if not boolean(preflight["occupancy_complete"]):
        raise ValueError("自动选时需要完整占据采样")
    trigger, count, weight = occupancy_trigger(
        source, preflight["occupancy_position_m"], preflight["occupancy_time_s"],
        particle_ids=preflight["occupancy_particle_id"], window_s=window_s, in_capture_region=in_capture_region,
    )
    result = {"source_count": len(source.particle_id), "trigger_s": trigger,
              "occupancy_count": count.tolist(), "occupancy_weight": weight.tolist(),
              "interface_counts": None}
    if trigger is None:
        return result
    compare = prepare_prefix_check(source, preflight["prefix"], before_s=trigger,
                                   position_atol_m=position_atol_m, velocity_atol_m_s=velocity_atol_m_s,
                                   required_keys=required_prefix_keys)
    formal = trace(source, quench_s=trigger)
    source.require_same_births(formal["source"])
    compare(formal["prefix"])
    selections = tuple(selections)
    counts = ordered_arrivals(source, formal["observations"], selections)
    if selections:
        result["interface_counts"] = counts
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
    local[0, 0] = [0.17, 0, 0]
    local[1:3, 1] = [0.17, 0, 0]
    world = IP_COMPATIBLE_FRAME.position(local, allow_absent=True)
    restored = IP_COMPATIBLE_FRAME.local_position(world, allow_absent=True)
    if not np.allclose(local, restored, equal_nan=True):
        raise RuntimeError("IP 兼容坐标往返失败")
    axes = IP_COMPATIBLE_FRAME.vector(np.eye(3))
    np.testing.assert_array_equal(axes, [[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    prefix = [(24, 1e-6, world[0, 0], np.zeros(3))]

    def trace(release, *, quench_s):
        if release is not source:
            raise RuntimeError("正式追踪替换了原始释放")
        return {"source": release, "occupancy_particle_id": release.particle_id,
                "occupancy_complete": True, "occupancy_position_m": restored,
                "occupancy_time_s": [1e-6, 2e-6, 3e-6], "prefix": prefix, "observations": ()}

    result = automatic(source, trace, window_s=window_s,
                       in_capture_region=lambda p: (start < p[..., 0]) & (p[..., 0] < end),
                       selections=(),
                       position_atol_m=0, velocity_atol_m_s=0, required_prefix_keys=[(24, 1e-6)])
    result["measurement"] = "offline occupancy and pose fixture"
    result["qualification_pending"] = ["actual interface alignment and field coverage", "continuous transport"]
    return result


if __name__ == "__main__":
    print(json.dumps(offline_example(), indent=2))
