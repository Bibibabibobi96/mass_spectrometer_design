"""Place an OA and a single-reflection analyzer on the experiment clock."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType

import numpy as np

from ...analysis.beam import segment_times
from ...analysis.sensitivity import central_slopes
from ...components.orthogonal_accelerator.acceleration import ThreeZone
from ...components.single_reflection_tof.ion_mirror import Reflectron
from ...fields.drive import PulseDrive, StaticDrive
from ...fields.wiring import DriveTable
from ...fields.accuracy import FieldAccuracy, Refinement
from ...geometry.extent import transition
from ...fields.electric import AxialVoltages
from ...geometry.layout import Instance, Layout
from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane, check_connection
from ...physics.quantities import real64


def pulse_intervals(observation, *, pulse_start_s):
    """Four time contributions for the first complete single-reflection branch."""
    path = (("oa", "exit_grid", 1), ("tof", "mirror_entrance", 1),
            ("tof", "mirror_entrance", -1), ("tof", "detector", -1))
    selections = (dict(plane=(instance, plane), direction=d, crossing=1) for instance, plane, d in path)
    return segment_times(observation, selections, origin_s=real64(pulse_start_s))


@dataclass(frozen=True)
class Instrument:
    accelerator: ThreeZone
    downstream: Reflectron
    name: str
    drives: Mapping[str, StaticDrive | PulseDrive]
    oa_placement: Placement = field(default_factory=Placement)
    tof_placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if (not isinstance(self.accelerator, ThreeZone) or not isinstance(self.downstream, Reflectron)
                or not isinstance(self.name, str) or not self.name.strip()
                or not all(isinstance(p, Placement) for p in (self.oa_placement, self.tof_placement))):
            raise ValueError("Specify name, three-zone accelerator, reflectron and poses")
        drives = dict(self.drives)
        self.accelerator.require_drives(drives)
        object.__setattr__(self, "drives", MappingProxyType(drives))

    def _parts(self):
        return ("oa", self.accelerator, self.oa_placement), ("tof", self.downstream, self.tof_placement)

    def _layout(self, *, solids):
        return Layout(self.name, tuple(Instance(name, pose, planes=part.planes,
                                               electrodes=part.electrodes if solids else ())
                                       for name, part, pose in self._parts()))

    @cached_property
    def layout(self):
        return self._layout(solids=True)

    @cached_property
    def planes(self):
        return self._layout(solids=False).planes

    @property
    def ideal_grids(self):
        return tuple(replace(g, plane=g.plane.placed(pose, instance=name))
                     for name, part, pose in self._parts() for g in part.ideal_grids)

    @property
    def required_bores(self):
        return tuple((name, key) for name, part, _ in self._parts() for key in part.required_bores)

    def group_drives(self):
        oa = self.accelerator.group_drives(self.drives)
        return DriveTable.assemble(DriveTable({("oa", k): d for k, d in oa.items()}),
                                   DriveTable({("tof", k): StaticDrive(v)
                                               for k, v in self.downstream.potentials_v.items()}))

    def accuracy(self, overall, *, oa_divisions, fringe_m, drift, mirror_divisions):
        """Explicit straight drift. Include both owners' local requirements once."""
        oa = self.accelerator.refinements(divisions=oa_divisions, fringe_m=fringe_m)
        mirror = self.downstream.refinements(divisions=mirror_divisions, fringe_m=fringe_m)
        planes = {p.key: p for p in self.planes}
        span = transition(planes["oa", "exit_grid"], planes["tof", "mirror_entrance"], margin_m=fringe_m)
        local = tuple(item.placed(pose, instance=name)
                      for name, items, pose in (("oa", oa, self.oa_placement), ("tof", mirror, self.tof_placement))
                      for item in items)
        return FieldAccuracy(overall, (*local, Refinement((self.name, "drift"), span, drift)))

    def trace(self, source, *, tracer, stop_s):
        """Ideal piecewise field for aligned, adjoining OA and TOF domains."""
        field, options = self._axial_inputs()
        return tracer(source, field, stop_s=stop_s, **options)

    def _axial_inputs(self):
        oa, tof = self.accelerator, self.downstream
        oa_edges = np.asarray(oa.edges_m) + self.oa_placement.require_translation()[2]
        tof_edges = np.asarray(tof.edges_m) + self.tof_placement.require_translation()[2]
        exit_grid = next(p for p in self.planes if p.key == ("oa", "exit_grid"))
        entrance = ObservationPlane.axial("drift_entrance", tof_edges[0], "tof",
                                          center_xy_m=np.add(tof.center_m, self.tof_placement.translation_m[:2]))
        check_connection(exit_grid, entrance, position_tolerance_m=1e-12, angular_tolerance_rad=0.)
        boundaries = (*oa.voltage_drives(self.drives), *(StaticDrive(v) for v in tof.endpoint_voltages_v))
        field = AxialVoltages(np.r_[oa_edges, tof_edges[1:]], boundaries)
        plate = tof.backplate.placed(self.tof_placement, instance="tof")
        return field, dict(planes=self.planes, end_electrodes=(plate,),
                           stop_on=(("tof", "detector"), -1))


def arrival_slope(instrument, source, *, tracer, stop_s, delta_z_m=None, delta_vz_m_s=None,
                  plane=("tof", "detector"), direction=-1, crossing=1, base_trace=None):
    """Differentiate arrival at fixed birth time in s/m (z) or s²/m (vz)."""
    if (delta_z_m is None) == (delta_vz_m_s is None):
        raise ValueError("Choose position or velocity perturbation exclusively")
    if delta_z_m is not None:
        column_name, delta, variable, unit = "position_m", delta_z_m, "birth_z_m", "s/m"
    else:
        column_name, delta, variable, unit = "velocity_m_s", delta_vz_m_s, "birth_vz_m_s", "s²/m"
    delta = real64(delta)
    if delta/2 <= 0 or crossing is None:
        raise ValueError("Specify positive finite perturbation and unique crossing")
    axial_field, options = instrument._axial_inputs()
    by_scale = []
    original_ids = set(source.particle_id.tolist())
    common_ids = original_ids.copy()
    method = None
    reference = replace(source, role="reference")
    values = getattr(source, column_name)[:, 2]
    for sign in (-1, 1):
        half = values + sign*(delta/2)
        if np.any((half == values) | (half == values + sign*delta)):
            raise ValueError("Birth precision cannot resolve both perturbations")
    for step in (0., -delta, delta, -delta/2, delta/2):
        births = reference.shifted(**{column_name: (0., 0., step)}) if step else source
        if step == 0. and base_trace is not None:
            trace = base_trace
        else:
            trace = tracer(births, axial_field, stop_s=stop_s, **options)
        trace.require_conditions(axial_field, stop_s=stop_s, **options)
        if method is not None and trace.observation.method != method:
            raise ValueError("Reference and perturbation require same tracer")
        method = trace.observation.method
        trace.observation.require_recorded_window()
        arrivals = trace.observation.select(plane=plane, direction=direction, crossing=crossing)
        arrivals.source.require_same_births(births)
        accepted = dict(zip(arrivals.particle_id.tolist(), arrivals.time_s.tolist(), strict=True))
        if len(accepted) != len(arrivals.particle_id):
            raise ValueError("Repeated particle crossing prevents arrival slope calculation")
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
    def column(run):
        return np.array([run[0][pid] for pid in stable], dtype=np.float64)[:, None]

    slopes = central_slopes(steps=[delta], minus=column(minus), plus=column(plus),
                            half_minus=column(half_minus), half_plus=column(half_plus))
    return {"variable": variable, "derivative_unit": unit,
            "common_ids": sorted(common_ids), "stable_ids": stable,
            "changed_branch_ids": sorted(common_ids.difference(stable)),
            "arrivals_per_run": [len(arrivals) for arrivals, _ in by_scale],
            "unobserved_ids_per_run": [sorted(original_ids - arrivals.keys()) for arrivals, _ in by_scale],
            "coarse": dict(zip(stable, slopes.coarse[:, 0].tolist(), strict=True)),
            "fine": dict(zip(stable, slopes.fine[:, 0].tolist(), strict=True))}
