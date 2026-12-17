"""Recover the surveyed OA mounting and MR surfaces from archived assembly records."""

import numpy as np

from ...geometry.placement import Placement
from ...geometry.shapes import ObservationPlane
from ...physics.quantities import real64, vector


_MR_FRAME = "astral.xyz.reflection_z.drift_y.transverse_x.v2"


def _metres(coordinates_mm):
    return np.multiply(vector(coordinates_mm, 3), .001)


def oa_placement(record):
    pose = record["oa_pose"]
    if (pose["from_frame_id"] != "orthogonal_accelerator_exit_origin_v1"
            or pose["to_frame_id"] != _MR_FRAME):
        raise ValueError("OA 安装位姿与装配坐标系不符")
    return Placement(pose["rotation"], _metres(pose["translation_mm"]))


def detector_geometry(record):
    face = record["incident_plane"]
    if face["frame_id"] != _MR_FRAME or face["instance_id"] != "mr_entry":
        raise ValueError("探测面与 MR 实例或坐标系不符")
    rectangle = face["rectangle"]
    u, v = rectangle["axes"]
    widths = vector(rectangle["half_widths_mm"], 2)
    plane = ObservationPlane(face["surface_id"], _metres(face["center_mm"]), face["instance_id"],
                             normal=face["normal"], width_axis=u, half_widths_m=np.multiply(widths, .001))
    if not np.allclose(np.cross(plane.normal, plane.width_axis), vector(v, 3), rtol=0., atol=1e-12):
        raise ValueError("历史探测面第二轴与法向和第一轴不符")
    offset = real64(face["offset_mm"]) * .001
    if offset <= 0:
        raise ValueError("历史探测面偏移须为正")
    return plane, offset


def observation_planes(protocol, scale):
    planes = {}
    for name, row in protocol["plane_observation_authority"].items():
        if row["frame_id"] != _MR_FRAME:
            raise ValueError("MR 观测面不属于该装配坐标系")
        radius = real64(row["radius_mm"]) * .001 if "radius_mm" in row else None
        plane = ObservationPlane(name, _metres(row["center_mm"]), "mr_entry",
                                 normal=row["normal"], radius_m=radius)
        planes[name] = plane.scaled(scale)
    return planes
