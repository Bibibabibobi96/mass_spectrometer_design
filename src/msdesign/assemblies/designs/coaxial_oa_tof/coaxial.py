"""Coaxial OA and single-reflection TOF software example."""

from ....components.orthogonal_accelerator.acceleration import axial_accelerator
from ....components.ion_mirror.gridded import GriddedMirror
from ....components.collector.collector import PlanarCollector
from ....geometry.solids import Cylinder
from ....components.orthogonal_accelerator.geometry import open_plates
from ....physics.quantities import real64, vector
from ....geometry.placement import Placement
from .housing import FlightTube
from .instrument import Instrument


def coaxial_design(*, oa_edges_m=(0., .005, .01, .02), oa_placement=None,
                   detector_center_m=(.010, 0.), detector_z_m=None, drift_m=.1):
    """Open-plate demonstration with a single mirror stage and an independently mounted detector."""
    oa_edges_m = tuple(oa_edges_m)
    if len(oa_edges_m) < 3:
        raise ValueError("Open-plate example needs at least one intermediate grid")
    oa_edges_m = vector(oa_edges_m, len(oa_edges_m))
    repeller_z, first_grid_z, *_, exit_z = oa_edges_m
    half_width_m = .004
    plates, passages = open_plates(repeller_z, first_grid_z, aperture_m=2*half_width_m)
    oa = axial_accelerator(
        edges_m=oa_edges_m,
        electrodes=plates, required_bores=passages,
        half_width_m=half_width_m)
    drift = real64(drift_m)
    if drift <= 0:
        raise ValueError("Specify a positive mirror clearance")
    mirror = GriddedMirror(stages_m=(.1,), bore_radius_m=.015, ring_radius_m=.02,
                           ring_thickness_m=.001, ring_counts=(3,))
    front = Placement() if oa_placement is None else oa_placement
    mirror_placement = front.compose(Placement(translation_m=(0., 0., exit_z+drift)))
    depth = mirror.edges_m[-1] + mirror.ring_thickness_m
    tube = FlightTube(.03, .002, .001, exit_z + drift + depth + .01 + .005 + .001)
    z = exit_z if detector_z_m is None else real64(detector_z_m)
    face = Placement(translation_m=(*vector(detector_center_m, 2), z))
    return Instrument(oa, mirror, PlanarCollector(Cylinder(.004, .001)), tube, "coaxial_oa_tof",
                      mirror_placement, front.compose(face),
                      front.compose(Placement(translation_m=(0., 0., -.005))), front)


def coaxial_example(*, potentials_v=(100., 70., 30., 0.), pulse_start_s=2e-6,
                    pulse_stop_s=12e-6, mirror_potentials_v=(0., 200.), **dimensions):
    design = coaxial_design(**dimensions)
    oa = design.accelerator
    on = dict(zip((p.name for p in oa.planes), potentials_v, strict=True))
    drives = oa.pulse(on, dict.fromkeys(on, 0.), start_s=pulse_start_s, stop_s=pulse_stop_s)
    return design.bind(drives, design.mirror.static_drives(mirror_potentials_v))
