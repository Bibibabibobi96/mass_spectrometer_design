"""Place an OA and a single-reflection analyzer on the experiment clock."""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from ....analysis.beam import segment_times
from ....components.orthogonal_accelerator.acceleration import Accelerator
from ....components.single_reflection_tof.ion_mirror import Reflectron
from ....fields.drive import StaticDrive
from ....fields.wiring import DriveTable
from ....fields.accuracy import FieldAccuracy, Refinement
from ....geometry.extent import transition
from ....fields.electric import AxialVoltages
from ...assembly import Assembly, Mount
from ....geometry.placement import Placement
from ....geometry.shapes import ObservationPlane, check_connection
from ....physics.quantities import real64


def pulse_intervals(observation, *, pulse_start_s):
    """Four time contributions for the first complete single-reflection branch."""
    path = (("oa", "exit_grid", 1), ("tof", "mirror_entrance", 1),
            ("tof", "mirror_entrance", -1), ("tof", "detector", -1))
    selections = (dict(plane=(instance, plane), direction=d, crossing=1) for instance, plane, d in path)
    return segment_times(observation, selections, origin_s=real64(pulse_start_s))


@dataclass(frozen=True)
class Instrument:
    accelerator: Accelerator
    downstream: Reflectron
    name: str
    oa_placement: Placement = field(default_factory=Placement)
    tof_placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if (not isinstance(self.accelerator, Accelerator) or not isinstance(self.downstream, Reflectron)
                or not isinstance(self.name, str) or not self.name.strip()
                or not all(isinstance(p, Placement) for p in (self.oa_placement, self.tof_placement))):
            raise ValueError("Specify name, axial accelerator, reflectron and poses")

    @cached_property
    def assembly(self):
        return Assembly((Mount("oa", self.accelerator, self.oa_placement),
                         Mount("tof", self.downstream, self.tof_placement)))

    @cached_property
    def layout(self):
        return self.assembly.layout(self.name, planes=True)

    @cached_property
    def planes(self):
        return self.assembly.layout(self.name, electrodes=False, planes=True).planes

    @property
    def ideal_grids(self):
        return tuple(replace(g, plane=g.plane.placed(pose, instance=name))
                     for name, (part, pose) in self.assembly.instances.items() for g in part.ideal_grids)

    @property
    def required_bores(self):
        return tuple((name, key) for name, (part, _) in self.assembly.instances.items()
                     for key in part.required_bores)

    def bind(self, oa_drives, endpoint_voltages_v):
        channels = {("oa", k): drive for k, drive in oa_drives.items()}
        channels.update({("tof", k): StaticDrive(v)
                         for k, v in zip(self.downstream.endpoints, endpoint_voltages_v, strict=True)})
        return OperatingPoint(self, self.wiring.bind(channels))

    @cached_property
    def wiring(self):
        return self.assembly.wiring()

    def accuracy(self, overall, *, oa_divisions, fringe_m, drift, mirror_divisions):
        """Explicit straight drift. Include both owners' local requirements once."""
        oa = self.assembly.refinements("oa", divisions=oa_divisions, fringe_m=fringe_m)
        mirror = self.assembly.refinements("tof", divisions=mirror_divisions, fringe_m=fringe_m)
        planes = {p.key: p for p in self.planes}
        span = transition(planes["oa", "exit_grid"], planes["tof", "mirror_entrance"], margin_m=fringe_m)
        return FieldAccuracy(overall, (*oa, *mirror, Refinement((self.name, "drift"), span, drift)))


@dataclass(frozen=True)
class OperatingPoint:
    design: Instrument
    drives: DriveTable

    def __post_init__(self):
        if type(self.drives) is not DriveTable or self.drives.wiring != self.design.wiring:
            raise ValueError("Drives must match the installed OA and mirror connections")

    def trace(self, source, *, tracer, stop_s):
        """Ideal piecewise field for aligned, adjoining OA and TOF domains."""
        field, options = self.axial_inputs()
        return tracer(source, field, stop_s=stop_s, **options)

    def axial_inputs(self):
        design = self.design
        oa, tof = design.accelerator, design.downstream
        inputs = self.drives.channels
        front = oa.axial_drives({k: v for (owner, k), v in inputs.items() if owner == "oa"})
        oa_edges = np.asarray(oa.edges_m) + design.oa_placement.require_translation()[2]
        tof_edges = np.asarray(tof.edges_m) + design.tof_placement.require_translation()[2]
        exit_grid = next(p for p in design.planes if p.key == ("oa", "exit_grid"))
        entrance = ObservationPlane.axial("drift_entrance", tof_edges[0], "tof",
                                          center_xy_m=np.add(tof.center_m, design.tof_placement.translation_m[:2]))
        check_connection(exit_grid, entrance, position_tolerance_m=1e-12, angular_tolerance_rad=0.)
        boundaries = (*front, *(inputs["tof", key] for key in tof.endpoints))
        field = AxialVoltages(np.r_[oa_edges, tof_edges[1:]], boundaries)
        plate = tof.backplate.placed(design.tof_placement, instance="tof")
        return field, dict(planes=design.planes, end_electrodes=(plate,),
                           stop_on=(("tof", "detector"), -1))
