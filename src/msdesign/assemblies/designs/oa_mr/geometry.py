"""Recover the surveyed OA mounting and MR surfaces from archived assembly records."""

import numpy as np

from ....geometry.placement import Placement, scale_factor
from ....geometry.shapes import ObservationPlane
from ....physics.quantities import integer, real64, vector


_MR_FRAME = "astral.xyz.reflection_z.drift_y.transverse_x.v2"


def _metres(coordinates_mm):
    return np.multiply(vector(coordinates_mm, 3), .001)


def oa_placement(record):
    pose = record["oa_pose"]
    if (pose["from_frame_id"] != "orthogonal_accelerator_exit_origin_v1"
            or pose["to_frame_id"] != _MR_FRAME):
        raise ValueError("OA placement frame mismatch")
    return Placement(pose["rotation"], _metres(pose["translation_mm"]))


def detector_geometry(record):
    face = record["incident_plane"]
    if face["frame_id"] != _MR_FRAME or face["instance_id"] != "mr_entry":
        raise ValueError("Detector MR instance or frame mismatch")
    rectangle = face["rectangle"]
    u, v = rectangle["axes"]
    widths = vector(rectangle["half_widths_mm"], 2)
    plane = ObservationPlane(face["surface_id"], _metres(face["center_mm"]), face["instance_id"],
                             normal=face["normal"], width_axis=u, half_widths_m=np.multiply(widths, .001))
    if not np.allclose(np.cross(plane.normal, plane.width_axis), vector(v, 3), rtol=0., atol=1e-12):
        raise ValueError("Historical detector second axis inconsistent with normal and first axis")
    offset = real64(face["offset_mm"]) * .001
    if offset <= 0:
        raise ValueError("Historical detector offset must be positive")
    return plane, offset


def observation_planes(protocol, scale):
    planes = {}
    for name, row in protocol["plane_observation_authority"].items():
        if row["frame_id"] != _MR_FRAME:
            raise ValueError("MR observation plane outside assembly frame")
        radius = real64(row["radius_mm"]) * .001 if "radius_mm" in row else None
        plane = ObservationPlane(name, _metres(row["center_mm"]), "mr_entry",
                                 normal=row["normal"], radius_m=radius)
        planes[name] = plane.scaled(scale)
    return planes


def prism_geometry(protocol, scale, *, reference_id):
    """Bind the surveyed apertures to the ordered crossing convention before requesting a flight."""
    planes = observation_planes(protocol, scale)
    arm = protocol["mirror_turn"]
    entry = arm["entry_path"]
    route = [(row["observation_id"], row["direction"]) for row in entry]
    if (arm["frame_id"] != _MR_FRAME or integer(arm["particle_id"]) != reference_id
            or arm["arm_observation_id"] != "p2_low_field_reference"
            or route != [("first_prism_exit", "inward"), ("negative_mirror_entrance", "inward"),
                         ("negative_mirror_entrance", "outward"), ("second_prism_entry", "outward")]):
        raise ValueError("Prism path, frame or reference particle mismatch")

    def interval(mm):
        lo, hi = vector(mm, 2)
        if lo >= hi:
            raise ValueError("Prism aperture and turning intervals must increase")
        return lo*factor, hi*factor

    factor = .001*scale_factor(scale)
    limits = arm["mirror_regions"]["positive"]
    return tuple(planes.values()), dict(
        first_prism_exit=planes["first_prism_exit"], negative_mirror_entrance=planes["negative_mirror_entrance"],
        second_prism_entry=planes["second_prism_entry"], second_entry_y_m=interval(entry[-1]["y_bounds_mm"]),
        p2_reference=planes[arm["arm_observation_id"]],
        p2_aperture_xy_m=tuple(interval(arm["arm_aperture_mm"][key]) for key in ("x_mm", "y_mm")),
        positive_mirror_bounds_z_m=interval((limits["z_min_mm"], limits["z_max_mm"])))
