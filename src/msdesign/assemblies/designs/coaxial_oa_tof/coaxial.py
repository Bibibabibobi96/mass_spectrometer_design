"""Coaxial OA and single-reflection TOF software example."""

from ....components.orthogonal_accelerator.acceleration import ShieldedAccelerator
from ....components.ion_mirror.gridded import GriddedMirror
from ....components.collector.collector import PlanarCollector
from ....geometry.solids import Cylinder
from ....physics.quantities import real64, vector
from ....geometry.placement import Placement
from ...assembly import Alignment
from .housing import FlightTube
from .instrument import Instrument


def coaxial_design(*, oa_edges_m=(0., .005, .01, .02), oa_placement=None,
                   detector_center_m=(.010, 0.), detector_z_m=None, drift_m=.1,
                   shield_setback_m=.002, **plate_dimensions):
    """Shielded demonstration with a single mirror stage and an independently mounted detector."""
    oa = ShieldedAccelerator(edges_m=oa_edges_m, shield_setback_m=shield_setback_m, **plate_dimensions)
    exit_z = oa.edges_m[-1]
    drift = real64(drift_m)
    if drift <= 0:
        raise ValueError("Specify a positive mirror clearance")
    mirror = GriddedMirror(stages_m=(.1,), bore_radius_m=.015, ring_radius_m=.02,
                           ring_thickness_m=.001, ring_counts=(3,))
    front = Placement() if oa_placement is None else oa_placement
    mirror_placement = Alignment("oa", "exit_grid", "entrance", drift)
    depth = mirror.edges_m[-1] + mirror.backplate_thickness_m
    tube = FlightTube(.03, .002, .001, exit_z + drift + depth + .01 + .005 + .001)
    xy = vector(detector_center_m, 2)
    face = (Alignment("oa", "exit_grid", "active", lateral_m=xy) if detector_z_m is None else
            front.compose(Placement(translation_m=(*xy, real64(detector_z_m)))))
    return Instrument(oa, mirror, PlanarCollector(Cylinder(.004, .001)), tube, "coaxial_oa_tof",
                      mirror_placement, face,
                      front.compose(Placement(translation_m=(0., 0., -.005))), front)


def coaxial_example(*, potentials_v=(100., 70., 30., 0.), pulse_start_s=2e-6,
                    pulse_stop_s=12e-6, mirror_potentials_v=(0., 200.), **dimensions):
    design = coaxial_design(**dimensions)
    oa = design.accelerator
    on = dict(zip((p.name for p in oa.planes), potentials_v, strict=True))
    drives = oa.pulse(on, dict.fromkeys(on, 0.), start_s=pulse_start_s, stop_s=pulse_stop_s)
    return design.bind(drives, design.mirror.static_drives(mirror_potentials_v))
