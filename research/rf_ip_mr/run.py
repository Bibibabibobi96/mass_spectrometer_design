"""Use one original release for the two-pass RF–IP–MR observation contract."""

import json

import numpy as np

from msdesign.analysis.beam.passage import ordered_arrivals
from msdesign.components.ion_processor import two_pressure_design
from msdesign.geometry.placement import Placement
from msdesign.compute.ion_processor import capture_replay
from msdesign.compute.replay import ReplayPass, ReplayBasis
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.physics.quantities import integer
from msdesign.tracing.snapshots import Snapshots
from msdesign.tracing.terminal import State, StopReason, TrackEnd


IP_COMPATIBLE_FRAME = Placement([[0, 0, -1], [1, 0, 0], [0, -1, 0]], [0, 0, 0.0098])


def automatic(source, trace, *, basis, instance, placement, candidate_times_s, window_s, in_capture_region, selections,
              position_atol_m, velocity_atol_m_s, required_prefix_keys, resolve_drives=None):
    """Report an explicitly selected sequence in one continuous observation."""
    path = []
    for selection in selections:
        if (set(selection) != {"plane", "direction", "crossing"}
                or integer(selection["direction"]) not in (-1, 1) or integer(selection["crossing"]) < 1):
            raise ValueError("Specify plane, direction ±1 and positive crossing number")
        path.append(selection)
    replay = capture_replay(source, trace, basis=basis, instance=instance, placement=placement,
                            candidate_times_s=candidate_times_s, window_s=window_s,
                            in_capture_region=in_capture_region, required_prefix_keys=required_prefix_keys,
                            resolve_drives=resolve_drives,
                            position_atol_m=position_atol_m, velocity_atol_m_s=velocity_atol_m_s)
    result = {"source_count": len(source.particle_id), "trigger_s": replay.trigger_s,
              "available_s": replay.control.trigger.available_s if replay.control else None,
              "candidate_times_s": replay.candidate_times_s.tolist(), "window_s": replay.window_s,
              "peak_times_s": replay.peak_times_s.tolist(),
              "selected_ids": replay.selected_ids.tolist(),
              "occupancy_count": replay.occupancy_count.tolist(),
              "occupancy_weight": replay.occupancy_weight.tolist(), "interfaces": None}
    if replay.trigger_s is not None and path:
        if replay.observation is None:
            raise ValueError("Missing replay interface observations")
        stages = ordered_arrivals(source, replay.observation, path)
        result["interfaces"] = [dict(plane=s.plane, direction=s.direction, crossing=s.crossing,
                                     population=s.population._asdict(), entered=s.entered._asdict(),
                                     arrived=s.arrived._asdict(), not_arrived_ids=s.not_arrived_ids,
                                     cumulative_fraction=s.cumulative_fraction,
                                     conditional_fraction=s.conditional_fraction) for s in stages]
    return result


def offline_example(*, window_s=(1e-6, 3e-6), capture_axial_m=None):
    ip = two_pressure_design()
    start, end = (ip.split_m, ip.split_m+ip.low_m) if capture_axial_m is None else capture_axial_m
    if not np.isfinite([start, end]).all() or start >= end:
        raise ValueError("Capture window must be finite and increasing")
    # A boundary counterexample: two admitted particles and one late birth.
    # The fixture has no RF/IP/MR fields and establishes occupancy logic only.
    source = ParticleRelease(ion(524, 1), [24, 64, 80], [1, 3, 5], [0, 0, 4e-6],
                             np.zeros((3, 3)), np.zeros((3, 3)))
    local = np.full((3, 3, 3), np.nan)
    local[:, :2] = [0., 0., 0.]
    local[0, 0, 0] = ip.extraction_x_m
    local[1:3, 1, 0] = ip.extraction_x_m
    world = IP_COMPATIBLE_FRAME.position(local, allow_absent=True)
    # Even the earliest possible trigger has a strictly earlier common sample.
    prefix = [(24, State(0., source.position_m[0], source.velocity_m_s[0])),
              (24, State(1e-6, world[0, 0], np.zeros(3)))]
    times = (1e-6, 2e-6, 3e-6)

    basis = ReplayBasis("fixture-clock-v1", "fixture-positions-v2", "no-field", None)
    ends = tuple(TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=max(t, times[-1]))
                 for pid, t in zip(source.particle_id, source.time_s, strict=True))

    def trace(release, *, controls):
        if release is not source:
            raise RuntimeError("Replay replaced the original release")
        grid = Snapshots(release, times, release.particle_id, world, ends)
        return ReplayPass(release, basis, controls, prefix, snapshots=grid)

    result = automatic(source, trace, basis=basis, instance="ip", placement=IP_COMPATIBLE_FRAME,
                       candidate_times_s=times, window_s=window_s,
                       in_capture_region=lambda p: (start < p[..., 0]) & (p[..., 0] < end),
                       selections=(),
                       position_atol_m=0, velocity_atol_m_s=0, required_prefix_keys=[(24, 0.), (24, 1e-6)])
    result["measurement"] = "offline occupancy and pose fixture"
    result["qualification_pending"] = ["actual interface alignment and field coverage", "continuous transport"]
    return result


if __name__ == "__main__":
    print(json.dumps(offline_example(), indent=2))
