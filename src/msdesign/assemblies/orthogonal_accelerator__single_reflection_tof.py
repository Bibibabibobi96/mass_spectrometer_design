"""Place an OA and a single-reflection analyzer on the experiment clock."""

from dataclasses import dataclass, replace

import numpy as np

from ..fields.electric import AxialField
from ..geometry.placement import Placement


@dataclass(frozen=True)
class Instrument:
    name: str
    instances: tuple
    drives: dict

    def trace(self, source, *, tracer, stop_s):
        """Ideal piecewise field for aligned, adjoining OA and TOF domains."""
        (_, oa, oa_pose), (_, tof, tof_pose) = self.instances
        for pose in (oa_pose, tof_pose):
            if not np.allclose(pose.rotation, np.eye(3), rtol=0, atol=1e-12):
                raise ValueError("合用解析场须采用同向世界 z 轴")
        oa_edges = oa.field.edges_m + oa_pose.translation_m[2]
        tof_edges = tof.field.edges_m + tof_pose.translation_m[2]
        if not np.isclose(oa_edges[-1], tof_edges[0], rtol=0, atol=1e-12):
            raise ValueError("合用解析场须让 OA 出口与 TOF 漂移入口相接")
        field = AxialField(np.r_[oa_edges, tof_edges[1:]], np.r_[oa.field.ez_v_m, tof.field.ez_v_m])
        planes = tuple(replace(p, z_m=p.z_m+pose.translation_m[2],
                               center_m=tuple(np.asarray(p.center_m)+pose.translation_m[:2]))
                       for _, component, pose in self.instances for p in component.planes)
        return tracer(source, field, planes=planes, stop_s=stop_s,
                           voltage_drives=oa.voltage_drives(self.drives),
                           backplate=True, detector_terminal=True)

    def containing(self, world_point_m):
        return tuple((name, body.name) for name, component, pose in self.instances
                     for body in component.electrodes
                     if body.contains((np.asarray(world_point_m)-pose.translation_m) @ pose.rotation))


def assemble(accelerator, downstream, *, name, placement=None, oa_placement=None, drives=None):
    """Bind the physical instances and OA group drives to their shared clock."""
    identity = Placement(np.eye(3), np.zeros(3))
    return Instrument(name, (("oa", accelerator, oa_placement or identity),
                             ("tof", downstream, placement or identity)), dict(drives or {}))


def arrival_slope(instrument, source, *, tracer, delta, stop_s, variable="position_m"):
    """Differentiate arrival per original ID and report common support at both scales."""
    if variable not in ("position_m", "velocity_m_s") or not np.isfinite(delta) or delta <= 0:
        raise ValueError("需指定位置或速度的有限正扰动")
    by_scale = []
    common_ids = set(source.particle_id.tolist())
    for step in (0., -delta, delta, -delta/2, delta/2):
        column = getattr(source, variable).copy()
        column[:, 2] += step
        trace = instrument.trace(replace(source, **{variable: column}), tracer=tracer, stop_s=stop_s)
        arrivals = trace.observation.select(plane=("tof", "detector"), direction=-1, crossing=1)
        accepted = dict(zip(arrivals.particle_id.tolist(), arrivals.time_s.tolist()))
        branches = {pid: (tuple(segment.zone for segment in trace.segments if segment.particle_id == pid),
                          tuple(turn[3] for turn in trace.turns if turn[0] == pid))
                    for pid in accepted}
        by_scale.append((accepted, branches))
        common_ids &= accepted.keys()
    base, minus, plus, half_minus, half_plus = by_scale
    stable = sorted(pid for pid in common_ids if all(branches[pid] == base[1][pid]
                                                    for _, branches in by_scale))
    coarse = {pid: (plus[0][pid]-minus[0][pid])/(2*delta) for pid in stable}
    fine = {pid: (half_plus[0][pid]-half_minus[0][pid])/delta for pid in stable}
    return {"variable": variable, "common_ids": sorted(common_ids), "stable_ids": stable,
            "arrivals_per_run": [len(arrivals) for arrivals, _ in by_scale],
            "coarse": coarse, "fine": fine}
