"""Use one original release for the two-pass RF–IP–MR observation contract."""

import json

import numpy as np

from msdesign.assemblies.rf_multipole__ion_processor__multi_reflection_tof import (
    IP_COMPATIBLE_FRAME,
    check_prefix,
    local_position,
    ordered_arrivals,
)
from msdesign.components.ion_processor import occupancy_trigger
from msdesign.particles import ParticleRelease
from msdesign.physics import ion


def automatic(source, trace, *, window_s, in_capture_region, selections,
              position_atol_m, velocity_atol_m_s, required_prefix_keys):
    """Run a supplied tracker on the original release in both calls.

    The tracker provides complete occupancy at agreed candidate times, plus
    states sampled on the same prefix grid and complete interface observations.
    """
    preflight = trace(source, quench_s=None)
    if not preflight["occupancy_complete"]:
        raise ValueError("自动选时需要完整占据采样")
    trigger, count, weight = occupancy_trigger(
        source, preflight["occupancy_position_m"], preflight["occupancy_time_s"],
        window_s=window_s, in_capture_region=in_capture_region,
    )
    result = {"source_count": len(source.particle_id), "trigger_s": trigger,
              "occupancy_count": count.tolist(), "occupancy_weight": weight.tolist()}
    if trigger is None:
        return result
    formal = trace(source, quench_s=trigger)
    check_prefix(preflight["prefix"], formal["prefix"], before_s=trigger,
                 position_atol_m=position_atol_m, velocity_atol_m_s=velocity_atol_m_s,
                 required_keys=required_prefix_keys)
    result["interface_counts"] = ordered_arrivals(source, formal["observations"], selections)
    return result


def main():
    # A boundary counterexample: two admitted particles and one late birth.
    # The fixture has no RF/IP/MR fields and establishes occupancy logic only.
    source = ParticleRelease(ion(524, 1), [24, 64, 80], [1, 3, 5], [0, 0, 4e-6],
                             np.zeros((3, 3)), np.zeros((3, 3)))
    local = np.full((3, 3, 3), np.nan)
    local[0, 0] = [0.17, 0, 0]
    local[1:3, 1] = [0.17, 0, 0]
    world = IP_COMPATIBLE_FRAME.position(local)
    restored = local_position(IP_COMPATIBLE_FRAME, world)
    if not np.allclose(local, restored, equal_nan=True):
        raise RuntimeError("IP 兼容坐标往返失败")
    axes = IP_COMPATIBLE_FRAME.velocity(np.eye(3))
    np.testing.assert_array_equal(axes, [[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    prefix = [(24, 1e-6, world[0, 0], np.zeros(3))]
    calls = []

    def trace(release, *, quench_s):
        if release is not source:
            raise RuntimeError("正式追踪替换了原始释放")
        calls.append(quench_s)
        return {"occupancy_complete": True, "occupancy_position_m": restored,
                "occupancy_time_s": [1e-6, 2e-6, 3e-6], "prefix": prefix, "observations": ()}

    result = automatic(source, trace, window_s=(1e-6, 3e-6),
                       in_capture_region=lambda p: p[..., 0] > 0.13, selections=(),
                       position_atol_m=0, velocity_atol_m_s=0, required_prefix_keys=[(24, 1e-6)])
    if calls != [None, 2e-6]:
        raise RuntimeError("加权占据或同权时刻选择失败")
    result["measurement"] = "offline occupancy and pose fixture"
    result["historical_segmented_summary"] = {"100_u_captured": 0, "524_u_extracted": [81, 100]}
    result["qualification_pending"] = ["actual interface alignment and field coverage", "continuous transport"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
