"""Coaxial OA and single-reflection TOF software example."""

from ...components.orthogonal_accelerator.acceleration import three_zone
from ...components.single_reflection_tof.ion_mirror import Reflectron
from ...fields.drive import PulseDrive
from ...geometry.electrodes import Electrode
from ...physics.quantities import vector
from .instrument import assemble


def coaxial_example(*, potentials_v=(100., 70., 30., 0.), pulse_start_s=2e-6,
                    pulse_stop_s=12e-6, oa_edges_m=(0., .005, .01, .02),
                    oa_placement=None, tof_placement=None, detector_center_m=(.010, 0.),
                    detector_z_m=None, mirror_potentials_v=(0., 200.), drift_m=.1):
    """Build the example instrument without a particle source. Detector coordinates are TOF-local."""
    oa_edges_m = vector(oa_edges_m, 4)
    repeller_z, first_grid_z, _, exit_z = oa_edges_m
    oa = three_zone(
        edges_m=oa_edges_m, potentials_v=potentials_v,
        electrodes=(Electrode("repeller", "repeller", repeller_z-.001, repeller_z, (.006, .006)),
                    Electrode("ring1", "intermediate_grid_1", first_grid_z, first_grid_z+.0005, (.006, .006),
                              inner=(.004, .004))),
        half_width_m=.004)
    tof = Reflectron(
        entrance_z_m=exit_z, drift_m=drift_m, stages_m=(.1,), endpoint_voltages_v=mirror_potentials_v,
        bore_radius_m=.015, ring_radius_m=.02, ring_thickness_m=.001, ring_counts=(3,),
        shield_radius_m=.03, shield_wall_m=.002, shield_back_z_m=-.005,
        shield_cap_m=.001, shield_gap_m=.01, detector_center_m=detector_center_m,
        detector_z_m=detector_z_m,
        detector_radius_m=.004, detector_thickness_m=.001)
    drives = {name: PulseDrive(voltage, pulse_start_s, pulse_stop_s)
              for name, voltage in oa.potentials_v.items()}
    return assemble(oa, tof, name="coaxial_software_demonstration_v1", oa_placement=oa_placement,
                    placement=tof_placement or oa_placement, drives=drives)
