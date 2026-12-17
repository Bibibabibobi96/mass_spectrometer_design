"""Place an OA and a single-reflection analyzer on the experiment clock."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from ...components.orthogonal_accelerator.acceleration import ThreeZone
from ...components.single_reflection_tof.ion_mirror import Reflectron
from ...fields.drive import PulseDrive, StaticDrive
from ...fields.electric import AxialField
from ...geometry.placement import Placement
from ...physics.quantities import real64
from ...tracing.observations import parent_indices


@dataclass(frozen=True)
class Instrument:
    name: str
    instances: tuple
    drives: Mapping[str, StaticDrive | PulseDrive]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("装配名称须为非空字符串")
        instances = tuple(tuple(entry) for entry in self.instances)
        (oa_name, oa, front), (tof_name, tof, rear) = instances
        if ((oa_name, tof_name) != ("oa", "tof") or not isinstance(oa, ThreeZone)
                or not isinstance(tof, Reflectron) or not isinstance(front, Placement)
                or not isinstance(rear, Placement)):
            raise ValueError("装配须按 oa、tof 提供三区加速器、单反射分析器及各自位姿")
        drives = dict(self.drives)
        if not drives.keys() <= oa.potentials_v.keys() or any(
            not isinstance(drive, (StaticDrive, PulseDrive)) for drive in drives.values()
        ):
            raise ValueError("须为已有 OA 电势组指定静态或脉冲驱动")
        object.__setattr__(self, "instances", instances)
        object.__setattr__(self, "drives", MappingProxyType(drives))

    def trace(self, source, *, tracer, stop_s):
        """Ideal piecewise field for aligned, adjoining OA and TOF domains."""
        field, options = self._axial_inputs()
        return tracer(source, field, stop_s=stop_s, **options)

    def _axial_inputs(self):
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
        return field, dict(planes=planes, voltage_drives=oa.voltage_drives(self.drives),
                           backplate=True, stop_on=(("tof", "detector"), -1))

    def containing(self, world_point_m):
        return tuple((name, body.name) for name, component, pose in self.instances
                     for body in component.electrodes
                     if body.contains((np.asarray(world_point_m)-pose.translation_m) @ pose.rotation))


def assemble(accelerator, downstream, *, name, placement=None, oa_placement=None, drives=None):
    """Bind the physical instances and OA group drives to their shared clock."""
    identity = Placement(np.eye(3), np.zeros(3))
    return Instrument(name, (("oa", accelerator, oa_placement or identity),
                             ("tof", downstream, placement or identity)), drives or {})


def arrival_slope(instrument, source, *, tracer, stop_s, delta_z_m=None, delta_vz_m_s=None,
                  plane=("tof", "detector"), direction=-1, crossing=1, base_trace=None):
    """Differentiate arrival at fixed birth time in s/m (z) or s²/m (vz)."""
    if (delta_z_m is None) == (delta_vz_m_s is None):
        raise ValueError("只选择一种初始位置或速度扰动")
    if delta_z_m is not None:
        column_name, delta, variable, unit = "position_m", delta_z_m, "birth_z_m", "s/m"
    else:
        column_name, delta, variable, unit = "velocity_m_s", delta_vz_m_s, "birth_vz_m_s", "s²/m"
    delta = real64(delta)
    if delta <= 0 or crossing is None:
        raise ValueError("须指定有限正扰动和唯一过面序号")
    axial_field, options = instrument._axial_inputs()
    by_scale = []
    original_ids = set(source.particle_id.tolist())
    common_ids = original_ids.copy()
    for step in (0., -delta, delta, -delta/2, delta/2):
        births = source
        if step:
            column = getattr(source, column_name).copy()
            column[:, 2] += step
            births = replace(source, **{column_name: column})
        if step == 0. and base_trace is not None:
            trace = base_trace
            trace.require_conditions(axial_field, stop_s=stop_s, **options)
        else:
            trace = tracer(births, axial_field, stop_s=stop_s, **options)
        trace.observation.require_recorded_window()
        arrivals = trace.observation.select(plane=plane, direction=direction, crossing=crossing)
        parent_indices(births, arrivals, require_terminal_order=True)
        accepted = dict(zip(arrivals.particle_id.tolist(), arrivals.time_s.tolist(), strict=True))
        if len(accepted) != len(arrivals.particle_id):
            raise ValueError("同一粒子的指定穿面事件重复，不能计算到达时间斜率")
        branches = {
            pid: (tuple(segment.zone for segment in trace.segments
                        if segment.particle_id == pid and segment.start_s < time),
                  tuple(turn[3] for turn in trace.turns if turn[0] == pid and turn[1] < time))
            for pid, time in accepted.items()
        }
        by_scale.append((accepted, branches))
        common_ids &= accepted.keys()
    base, minus, plus, half_minus, half_plus = by_scale
    stable = sorted(pid for pid in common_ids if all(branches[pid] == base[1][pid]
                                                    for _, branches in by_scale))
    coarse = {pid: (plus[0][pid]-minus[0][pid])/(2*delta) for pid in stable}
    fine = {pid: (half_plus[0][pid]-half_minus[0][pid])/delta for pid in stable}
    return {"variable": variable, "derivative_unit": unit,
            "common_ids": sorted(common_ids), "stable_ids": stable,
            "arrivals_per_run": [len(arrivals) for arrivals, _ in by_scale],
            "unobserved_ids_per_run": [sorted(original_ids - arrivals.keys()) for arrivals, _ in by_scale],
            "coarse": coarse, "fine": fine}
