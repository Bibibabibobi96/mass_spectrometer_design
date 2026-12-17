"""Place an OA and a single-reflection analyzer on the experiment clock."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from ...components.orthogonal_accelerator.acceleration import ThreeZone
from ...components.single_reflection_tof.ion_mirror import Reflectron
from ...fields.drive import DriveTable, PulseDrive, StaticDrive
from ...fields.electric import AxialVoltages
from ...geometry.layout import Instance, Layout
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane, check_connection
from ...physics.quantities import real64


@dataclass(frozen=True)
class Instrument:
    layout: Layout
    drives: Mapping[str, StaticDrive | PulseDrive]

    def __post_init__(self):
        front, rear = self.layout.instances
        oa = front.component
        if ((front.name, rear.name) != ("oa", "tof") or not isinstance(oa, ThreeZone)
                or not isinstance(rear.component, Reflectron)):
            raise ValueError("装配须按 oa、tof 提供三区加速器、单反射分析器及各自位姿")
        drives = dict(self.drives)
        oa.require_drives(drives)
        object.__setattr__(self, "drives", MappingProxyType(drives))

    @property
    def ideal_grids(self):
        return tuple(replace(g, plane=g.plane.placed(part.placement, instance=part.name))
                     for part in self.layout.instances for g in part.component.ideal_grids)

    @property
    def required_bores(self):
        return tuple((part.name, key) for part in self.layout.instances for key in part.component.required_bores)

    def group_drives(self):
        """Assign even ideal boundaries to the owning instance, before native numbering."""
        front, rear = self.layout.instances
        oa = front.component.group_drives(self.drives)
        return DriveTable({(front.name, k): d for k, d in oa.items()} |
                          {(rear.name, k): StaticDrive(v) for k, v in rear.component.potentials_v.items()})

    def trace(self, source, *, tracer, stop_s):
        """Ideal piecewise field for aligned, adjoining OA and TOF domains."""
        field, options = self._axial_inputs()
        return tracer(source, field, stop_s=stop_s, **options)

    def _axial_inputs(self):
        front, rear = self.layout.instances
        oa, tof = front.component, rear.component
        oa_edges = np.asarray(oa.edges_m) + front.placement.require_translation()[2]
        tof_edges = np.asarray(tof.edges_m) + rear.placement.require_translation()[2]
        exit_grid = next(p for p in self.layout.planes if p.key == ("oa", "exit_grid"))
        entrance = ObservationPlane.axial("drift_entrance", tof_edges[0], rear.name,
                                          center_xy_m=np.add(tof.center_m, rear.placement.translation_m[:2]))
        check_connection(exit_grid, entrance, position_tolerance_m=1e-12, angular_tolerance_rad=0.)
        boundaries = (*oa.voltage_drives(self.drives), *(StaticDrive(v) for v in tof.endpoint_voltages_v))
        field = AxialVoltages(np.r_[oa_edges, tof_edges[1:]], boundaries)
        plate = tof.backplate.placed(rear.placement, instance=rear.name)
        return field, dict(planes=self.layout.planes, end_electrodes=(plate,),
                           stop_on=((rear.name, "detector"), -1))


def assemble(accelerator, downstream, *, name, placement=None, oa_placement=None, drives=None):
    """Bind the physical instances and OA group drives to their shared clock."""
    layout = Layout(name, (Instance("oa", accelerator, oa_placement or Placement()),
                           Instance("tof", downstream, placement or Placement())))
    return Instrument(layout, drives or {})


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
    method = None
    for step in (0., -delta, delta, -delta/2, delta/2):
        births = source
        if step:
            column = getattr(source, column_name).copy()
            column[:, 2] += step
            births = replace(source, **{column_name: column})
        if step == 0. and base_trace is not None:
            trace = base_trace
        else:
            trace = tracer(births, axial_field, stop_s=stop_s, **options)
        trace.require_conditions(axial_field, stop_s=stop_s, **options)
        if method is not None and trace.observation.method != method:
            raise ValueError("基准与扰动须采用同一追踪方法")
        method = trace.observation.method
        trace.observation.require_recorded_window()
        arrivals = trace.observation.select(plane=plane, direction=direction, crossing=crossing)
        arrivals.source.require_same_births(births)
        accepted = dict(zip(arrivals.particle_id.tolist(), arrivals.time_s.tolist(), strict=True))
        if len(accepted) != len(arrivals.particle_id):
            raise ValueError("同一粒子的指定穿面事件重复，不能计算到达时间斜率")
        branches = {pid: ([], []) for pid in accepted}
        for segment in trace.segments:
            pid = segment.particle_id
            if pid in accepted and segment.start_s < accepted[pid]:
                branches[pid][0].append(segment.zone)
        for turn in trace.turns:
            pid = turn.particle_id
            if pid in accepted and turn.state.time_s < accepted[pid]:
                branches[pid][1].append(turn.zone)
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
