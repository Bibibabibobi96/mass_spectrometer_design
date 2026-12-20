"""Coaxial OA and single-reflection TOF software example."""

from ....components.orthogonal_accelerator.acceleration import axial_accelerator
from ....components.single_reflection_tof.ion_mirror import Reflectron
from ....components.orthogonal_accelerator.geometry import open_plates
from ....physics.quantities import vector
from ....geometry.placement import Placement
from .instrument import Instrument


def coaxial_design(*, oa_edges_m=(0., .005, .01, .02), oa_placement=None, tof_placement=None,
                   detector_center_m=(.010, 0.), detector_z_m=None, drift_m=.1):
    """Open-plate demonstration with a single mirror stage and a TOF-local detector."""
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
    tof = Reflectron(
        entrance_z_m=exit_z, drift_m=drift_m, stages_m=(.1,),
        bore_radius_m=.015, ring_radius_m=.02, ring_thickness_m=.001, ring_counts=(3,),
        shield_radius_m=.03, shield_wall_m=.002, shield_back_z_m=-.005,
        shield_cap_m=.001, shield_gap_m=.01, detector_center_m=detector_center_m,
        detector_z_m=detector_z_m,
        detector_radius_m=.004, detector_thickness_m=.001)
    front = Placement() if oa_placement is None else oa_placement
    return Instrument(oa, tof, name="coaxial_software_demonstration_v1",
                      oa_placement=front, tof_placement=front if tof_placement is None else tof_placement)


def coaxial_example(*, potentials_v=(100., 70., 30., 0.), pulse_start_s=2e-6,
                    pulse_stop_s=12e-6, mirror_potentials_v=(0., 200.), **dimensions):
    design = coaxial_design(**dimensions)
    oa = design.accelerator
    on = dict(zip((p.name for p in oa.planes), potentials_v, strict=True))
    drives = oa.pulse(on, dict.fromkeys(on, 0.), start_s=pulse_start_s, stop_s=pulse_stop_s)
    return design.bind(drives, mirror_potentials_v)
