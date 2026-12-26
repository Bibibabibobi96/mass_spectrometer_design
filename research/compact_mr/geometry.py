"""Recover the surveyed OA mounting and MR surfaces from archived assembly records."""

import numpy as np

from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.assemblies.designs.dual_stripe_mr_tof import AnalyzerDesign, DualStripeAnalyzer, StripeCut
from msdesign.components.electrostatic_prism.wedge import RightAnglePrism
from msdesign.components.ion_mirror.planar_gridless import PlanarGridlessMirror, Plate
from msdesign.components.stripe_corrector import StripeProfile
from msdesign.geometry.curves import BSplineCurve
from msdesign.geometry.placement import Placement, scale_factor
from msdesign.geometry.shapes import ObservationPlane
from msdesign.geometry.stack import AffineLength
from msdesign.physics.quantities import integer, real64, vector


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
    def region(side):
        limits = arm["mirror_regions"][side]
        return interval((limits["z_min_mm"], limits["z_max_mm"]))

    return tuple(planes.values()), dict(
        first_prism_exit=planes["first_prism_exit"], negative_mirror_entrance=planes["negative_mirror_entrance"],
        second_prism_entry=planes["second_prism_entry"], second_entry_y_m=interval(entry[-1]["y_bounds_mm"]),
        p2_reference=planes[arm["arm_observation_id"]],
        p2_aperture_xy_m=tuple(interval(arm["arm_aperture_mm"][key]) for key in ("x_mm", "y_mm")),
        negative_mirror_bounds_z_m=region("negative"), positive_mirror_bounds_z_m=region("positive"))


def from_physical_model(model) -> DualStripeAnalyzer:
    """Read the explicit geometry fields of the frozen MR input at the SI boundary."""
    def metres(mm):
        return real64(mm) * 1e-3

    frame = model["coordinate_system"]["frame_id"]
    if frame != _MR_FRAME:
        raise ValueError("Expected the archived (x,y,z) frame")
    mirror = model["mirror"]
    stripe = model["dual_stripe"]["theory_profile"]

    def curve(edge):
        if (edge["basis"] != "cubic_bspline" or integer(edge["order"]) != 4
                or "weights" in edge or edge.get("periodic", False)):
            raise ValueError("Expected nonrational nonperiodic cubic B-spline")
        return BSplineCurve(degree=3, knots=edge["knots"],
                            control_points_m=[tuple(map(metres, row)) for row in edge["control_points_yz_mm"]])

    first, second = stripe["set_1"], stripe["set_2"]
    if first["upper_edge"]["basis"] != "constant_z":
        raise ValueError("First stripe upper edge needs constant z")
    shield, cap = mirror["grounded_inner_shield"], mirror["outer_e_closure"]
    entrance = metres(mirror["inner_face_z_mm"])
    shield_m = metres(shield["thickness_z_mm"])
    if abs(entrance + shield_m/2 - metres(mirror["half_separation_mm"])) > 1e-12:
        raise ValueError("Shield centre and inner face disagree")
    width, length = metres(mirror["outer_width_x_mm"]), metres(mirror["length_y_mm"])
    slot = (metres(mirror["beam_slot_width_mm"]), metres(mirror["beam_slot"]["length_y_mm"]))
    front = Plate(width, length, shield_m,
                  (metres(shield["slot_width_x_mm"]), metres(shield["slot_length_y_mm"])))
    active = tuple((key.lower(), Plate(width, length, metres(t), slot))
                   for t, key in zip(mirror["electrode_thicknesses_mm"], "ABCDE", strict=True))
    # The archived outer E cover is narrower than the active plate. Its width
    # is recorded in the CAD evidence, not in the active slot table.
    end = Plate(.120, length, metres(cap["thickness_z_mm"]))
    gaps = tuple(map(metres, mirror["inter_electrode_gaps_mm"]))
    groups = (("shield", "A"), *((n, n.upper()) for n, _ in active), ("cap", "E"))
    stack = PlanarGridlessMirror((("shield", front), *active, ("cap", end)), (0., *gaps, 0.), groups, ("A",))
    return DualStripeAnalyzer(stack, entrance, metres(mirror["centre_y_mm"]),
                              StripeProfile.flat_top(curve(first["lower_edge"]), metres(first["upper_edge"]["z_mm"])),
                              StripeProfile(curve(second["lower_edge"]), curve(second["upper_edge"])),
                              metres(model["dual_stripe_l0"]["manufactured_design_abs_drift_length_L_mm"]))


def editable_analyzer(model, *, start_bridge_m, end_bridge_m, share_mirror_supplies):
    """Build a new flat-ended proposal using surveyed electrode positions and profile spans."""
    spec = model["dual_stripe"]
    start, end = vector(spec["y_span_mm"], 2)
    low, high = vector(spec["theory_profile"]["active_y_span_mm"], 2)
    cut = StripeCut(AffineLength(), spec["thickness_x_mm"]*.001, start_bridge_m, end_bridge_m,
                    (low-start)*.001, (end-high)*.001)
    analyzer = AnalyzerDesign(from_physical_model(model), cut, cut, share_mirror_supplies,
                              common_opening_m=spec["beam_slot_width_mm"]*.001)
    mounts = [Mount("analyzer", analyzer)]
    for prism in model["prisms"]["electrodes"]:
        a, b = prism["polygons_yz_mm"]
        (left, lo), (hi, right) = prism["x_bands_mm"]
        y, z, y0, z0, y1, z1 = a
        h = y-y0
        if (a != b or left != -right or lo != -hi or y0 != y1
                or not np.allclose([z-z0, z1-z], h, rtol=0., atol=1e-12)):
            raise ValueError("Prism is not a symmetric right-angle pair")
        wall = .001*(right-hi)
        shape = RightAnglePrism(.001*h, .002*hi, wall, shield_thickness_m=wall)
        pose = Placement(translation_m=(0., .001*y, .001*z))
        mounts.append(Mount(prism["station"], shape, pose))
    return Assembly(tuple(mounts))
