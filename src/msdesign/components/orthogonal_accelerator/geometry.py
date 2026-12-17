"""Local planar electrodes of the orthogonal accelerator. Dimensions in metres."""
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Moved, bored


def _plate(name, group, center, z, width, thickness, aperture=None, port=None):
    shape = Box(width, width, thickness)
    if aperture is not None:
        shape = bored(shape, Box(aperture, aperture, thickness))
    if port is not None:
        position, size = port
        x, y, d = (a-b for a, b in zip(position, (*center, z), strict=True))
        tool = Moved(Box(*size), Placement(translation_m=(x, y, d-size[2]/2)))
        shape = Boolean("difference", shape.base, (*shape.tools, tool))
    return Electrode(Body(name, shape, Placement(translation_m=(*center, z))), group)


def open_plates(repeller_z_m, grid_z_m, *, aperture_m):
    plates = (
        _plate("repeller", "repeller", (0., 0.), repeller_z_m-.001, .012, .001),
        _plate("ring1", "intermediate_grid_1", (0., 0.), grid_z_m, .012, .0005, aperture_m),
    )
    return plates, (plates[1].body.name,)


def shielded_plates(g, ring_centers_m):
    center = (g["axis_x"], g["axis_y"])
    wall, rear = g["shield_wall"], g["shield_back_z"]
    end = g["shield_center_z"] + g["shield_span_z"]/2
    port = ((g["negative_x_face"]+wall/2, g["port_center_y"], g["port_center_z"]),
            (wall, g["numerical_port_width"], g["numerical_port_height"]))
    ground, outer = "grounded_shield", g["shield_outer_width"]
    width, thickness = g["electrode_width"], g["ring_thickness"]
    result = [_plate("shield_wall", ground, center, rear+wall, outer, end-rear-wall,
                     g["shield_inner_width"], port),
              _plate("shield_rear_cap", ground, center, rear, outer, wall),
              _plate("repeller", "repeller", center, g["repeller_front_z"]-g["repeller_thickness"],
                     width, g["repeller_thickness"])]
    passages = []
    for i, z in enumerate(ring_centers_m, 1):
        name = f"ring_{i:04d}"
        result.append(_plate(name, name, center, z-thickness/2, width, thickness, g["bore_width"]))
        passages.append(name)
    return tuple(result), tuple(passages)
