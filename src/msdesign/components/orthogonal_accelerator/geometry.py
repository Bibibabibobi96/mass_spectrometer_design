"""Local planar electrodes of the orthogonal accelerator. Dimensions in metres."""
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement
from ...geometry.solids import Boolean, Box, Cylinder, Moved, bored
from ...physics.quantities import real64


def _solid(size_m, thickness):
    if len(size_m) == 1:
        return Cylinder(real64(size_m[0])/2, thickness)
    if len(size_m) == 2:
        return Box(*size_m, thickness)
    raise ValueError("Specify one diameter or two full side lengths")


def _plate(name, group, center, z, size_m, thickness, aperture=None, port=None):
    shape = _solid(size_m, thickness)
    if aperture is not None:
        shape = bored(shape, _solid(aperture, thickness))
    if port is not None:
        position, size = port
        x, y, d = (a-b for a, b in zip(position, (*center, z), strict=True))
        tool = Moved(Box(*size), Placement(translation_m=(x, y, d-size[2]/2)))
        shape = Boolean("difference", shape.base, (*shape.tools, tool))
    return Electrode(Body(name, shape, Placement(translation_m=(*center, z))), group)


def open_plates(design):
    """The repeller face and ring entrance lie on the first two axial boundaries."""
    return (
        _plate("repeller", "repeller", (0., 0.), design.edges_m[0]-design.repeller_thickness_m,
               design.plate_size_m, design.repeller_thickness_m),
        _plate("ring1", "intermediate_grid_1", (0., 0.), design.edges_m[1],
               design.plate_size_m, design.ring_thickness_m, design.aperture_size_m),
    )


def shielded_plates(g, ring_centers_m, *, plate_size_m, aperture_size_m):
    """The historical enclosure keeps its square section and lateral access port."""
    center = (g["axis_x"], g["axis_y"])
    wall, rear = g["shield_wall"], g["shield_back_z"]
    end = g["shield_center_z"] + g["shield_span_z"]/2
    port = ((g["negative_x_face"]+wall/2, g["port_center_y"], g["port_center_z"]),
            (wall, g["numerical_port_width"], g["numerical_port_height"]))
    ground, outer = "grounded_shield", (g["shield_outer_width"],)*2
    inner, thickness = g["shield_inner_width"], g["ring_thickness"]
    if max(plate_size_m) >= inner:
        raise ValueError("OA plates must clear the grounded shield")
    result = [_plate("shield_wall", ground, center, rear+wall, outer, end-rear-wall,
                     (inner,)*2, port),
              _plate("shield_rear_cap", ground, center, rear, outer, wall),
              _plate("repeller", "repeller", center, g["repeller_front_z"]-g["repeller_thickness"],
                     plate_size_m, g["repeller_thickness"])]
    passages = []
    for i, z in enumerate(ring_centers_m, 1):
        name = f"ring_{i:04d}"
        result.append(_plate(name, name, center, z-thickness/2, plate_size_m, thickness, aperture_size_m))
        passages.append(name)
    return tuple(result), tuple(passages)
