"""Place an OA and a single-reflection analyzer on the experiment clock."""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from ....analysis.beam import directed_crossings, segment_times
from ....components.orthogonal_accelerator.acceleration import Accelerator
from ....components.ion_mirror.gridded import GriddedMirror
from ....components.ion_mirror.reflection import reflect
from ....components.orthogonal_accelerator.focusing import static_exit
from ....fields.drive import PulseDrive, breaks_s
from ....components.collector.collector import PlanarCollector
from ....fields.wiring import DriveTable
from ....fields.accuracy import FieldAccuracy, Refinement
from ....geometry.extent import transition
from ....fields.electric import AxialVoltages
from ...assembly import Assembly, Mount
from ....geometry.placement import Placement
from ....geometry.shapes import check_connection
from ....physics.quantities import real64
from .housing import FlightTube


def pulse_intervals(observation, *, pulse_start_s):
    """Four time contributions for the first complete single-reflection branch."""
    path = ((("oa", "exit_grid"), 1), (("mirror", "entrance"), 1),
            (("mirror", "entrance"), -1), (("detector", "incident"), -1))
    result = segment_times(observation, directed_crossings(path), origin_s=real64(pulse_start_s))
    # A turnaround inside the OA is not another mirror visit.
    entrance = observation.select(plane=("mirror", "entrance"), direction=1)
    if np.intersect1d(entrance.particle_id[entrance.crossing > 1], result.particle_ids).size:
        raise ValueError("Additional mirror visit before detection")
    return result


@dataclass(frozen=True)
class Instrument:
    accelerator: Accelerator
    mirror: GriddedMirror
    detector: PlanarCollector
    tube: FlightTube
    name: str
    mirror_placement: Placement
    detector_placement: Placement
    tube_placement: Placement
    oa_placement: Placement = field(default_factory=Placement)

    def __post_init__(self):
        if not (type(self.accelerator) is Accelerator and type(self.mirror) is GriddedMirror
                and type(self.detector) is PlanarCollector and type(self.tube) is FlightTube):
            raise TypeError("The coaxial design requires an OA, gridded mirror, collector and flight tube")

    @cached_property
    def assembly(self):
        return Assembly((Mount("oa", self.accelerator, self.oa_placement),
                         Mount("mirror", self.mirror, self.mirror_placement),
                         Mount("tube", self.tube, self.tube_placement),
                         Mount("detector", self.detector, self.detector_placement)))

    @cached_property
    def layout(self):
        return self.assembly.layout(self.name, planes=True)

    @cached_property
    def planes(self):
        return self.assembly.layout(self.name, electrodes=False, planes=True).planes

    def _optics(self):
        return ((k, self.assembly.instances[k]) for k in ("oa", "mirror"))

    @property
    def ideal_grids(self):
        return tuple(replace(g, plane=g.plane.placed(pose, instance=name))
                     for name, (part, pose) in self._optics() for g in part.ideal_grids)

    @property
    def required_bores(self):
        return tuple((name, key) for name, (part, _) in self._optics()
                     for key in part.required_bores)

    def bind(self, oa_drives, mirror_drives):
        channels = {("oa", k): drive for k, drive in oa_drives.items()}
        channels.update({("mirror", k): drive for k, drive in mirror_drives.items()})
        return OperatingPoint(self, self.wiring.bind(channels))

    @cached_property
    def wiring(self):
        return self.assembly.wiring()

    def accuracy(self, overall, *, oa_divisions, fringe_m, drift, mirror_divisions):
        """Explicit straight drift. Include both owners' local requirements once."""
        oa = self.assembly.refinements("oa", divisions=oa_divisions, fringe_m=fringe_m)
        mirror = self.assembly.refinements("mirror", divisions=mirror_divisions, fringe_m=fringe_m)
        planes = {p.key: p for p in self.planes}
        span = transition(planes["oa", "exit_grid"], planes["mirror", "entrance"], margin_m=fringe_m)
        return FieldAccuracy(overall, (*oa, *mirror, Refinement((self.name, "drift"), span, drift)))


@dataclass(frozen=True)
class OperatingPoint:
    design: Instrument
    drives: DriveTable

    def __post_init__(self):
        if type(self.drives) is not DriveTable or self.drives.wiring != self.design.wiring:
            raise ValueError("Drives must match the installed OA and mirror connections")

    @property
    def extraction_pulse(self):
        pulse = self.drives.channels["oa", "repeller"]
        if type(pulse) is not PulseDrive or pulse.count != 1:
            raise ValueError("Timing requires a unique extraction pulse")
        return pulse

    def extraction_intervals(self, trace):
        """Check the selected single-pulse, single-visit branch on this exact axial flight."""
        field, options = self.axial_inputs()
        trace.require_conditions(field, stop_s=trace.stop_s, **options)
        pulse = self.extraction_pulse
        result = pulse_intervals(trace.observation, pulse_start_s=pulse.start_s)
        if pulse.stop_s is not None and np.any(result.duration_s[:, 0] >= pulse.stop_s-pulse.start_s):
            raise ValueError("Selected arrivals did not exit during the extraction pulse")
        return result

    def trace(self, source, *, tracer, stop_s):
        """Ideal piecewise field for aligned OA and mirror, including the intervening field."""
        field, options = self.axial_inputs()
        return tracer(source, field, stop_s=stop_s, **options)

    def axial_inputs(self):
        design = self.design
        oa, mirror = design.accelerator, design.mirror
        inputs = self.drives.channels
        front = oa.axial_drives({k: v for (owner, k), v in inputs.items() if owner == "oa"})
        oa_edges = np.asarray(oa.edges_m) + design.oa_placement.require_translation()[2]
        mirror_edges = np.asarray(mirror.edges_m) + design.mirror_placement.require_translation()[2]
        design.detector_placement.require_translation()
        if design.detector.offset_m:
            raise ValueError("Axial stop at the collector requires a coincident incident plane")
        planes = {p.key: p for p in design.planes}
        drift = mirror_edges[0] - oa_edges[-1]
        if drift <= 0:
            raise ValueError("The coaxial design requires a positive exit-to-mirror distance")
        check_connection(planes["oa", "exit_grid"], planes["mirror", "entrance"],
                         position_tolerance_m=1e-12, angular_tolerance_rad=0., offset_m=(0., 0., drift))
        back = mirror.axial_drives({k: v for (owner, k), v in inputs.items() if owner == "mirror"})
        boundaries = (*front, *back)
        field = AxialVoltages(np.r_[oa_edges, mirror_edges], boundaries)
        plate = mirror.backplate.placed(design.mirror_placement, instance="mirror")
        return field, dict(planes=design.planes, end_electrodes=(plate,),
                           stop_on=(("detector", "incident"), -1))

    def plateau_responses(self, species, state, *, variable, order, velocity_gradient_s_inv):
        """Local coefficients at a specified OA state, with a field-free approach to the mirror."""
        field, options = self.axial_inputs()
        n = len(self.design.accelerator.planes)
        front, back = field.drives[:n], field.drives[n:]
        t = state.time_s
        z = state.position_m[2] - self.design.oa_placement.require_translation()[2]
        exit = static_exit(self.design.accelerator, species,
                           potentials_v=tuple(d.voltage_v(t) for d in front), birth_z_m=z,
                           birth_vz_m_s=state.velocity_m_s[2], birth_time_s=t, variable=variable,
                           velocity_gradient_s_inv=velocity_gradient_s_inv, order=order)
        end = exit.time_s[0]
        if any(t < edge <= end or (variable == "birth_time" and edge == t) for edge in breaks_s(front)):
            raise ValueError("Extraction spans an OA switch")
        potentials = tuple(d.voltage_v(end) for d in back)
        if front[-1].voltage_v(end) != potentials[0]:
            raise ValueError("Biased drift requires continuous propagation")
        visit = reflect(species, energy_v=exit.axial_energy_v[0], distance_m=self.design.mirror.edges_m,
                        potential_v=potentials, order=order)
        if visit.status != "return":
            raise ValueError("No interior return on this mirror branch")
        planes = {p.key: p for p in options["planes"]}
        detector = planes["detector", "incident"]
        if not field.edges_m[n-1] <= detector.z_m < field.edges_m[n]:
            raise ValueError("Detector must be in the external drift")
        return exit, visit, planes, breaks_s((front[-1], *back))
