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


def _plate(name, group, center, z, size_m, thickness, aperture=None):
    shape = _solid(size_m, thickness)
    if aperture is not None:
        shape = bored(shape, _solid(aperture, thickness))
    return Electrode(Body(name, shape, Placement(translation_m=(*center, z))), group)


def shielded_plates(design):
    """Build all metal around the same local axis. The side port admits a beam along +X."""
    center, plate = design.center_m, design.plate_size_m
    start, grid = design.edges_m[:2]
    back = start - design.repeller_thickness_m
    result = [_plate("repeller", "repeller", center, back, plate, design.repeller_thickness_m)]
    thickness = design.ring_thickness_m
    if design.ring_centers_m:
        for i, z in enumerate(design.ring_centers_m, 1):
            name = f"ring_{i:04d}"
            result.append(_plate(name, name, center, z-thickness/2, plate, thickness, design.aperture_size_m))
    else:
        result.append(_plate("ring1", "intermediate_grid_1", center, grid, plate, thickness,
                             design.aperture_size_m))

    gap, wall = design.shield_gap_m, design.shield_thickness_m
    inner = tuple(side + 2*gap for side in plate)
    outer = tuple(side + 2*wall for side in inner)
    rear = back - gap
    length = design.edges_m[-1] - design.shield_setback_m - rear
    width, height = design.port_width_m, design.port_height_m
    if width >= inner[-1] or height >= grid-start:
        raise ValueError("The OA side port must fit inside the shield width and first gap")
    shell = bored(_solid(outer, length), _solid(inner, length))
    # Cut from outside to the axis. A wall-thick tool leaves metal at the sides of a curved port.
    reach = outer[0]/2 + wall
    port = Moved(Box(reach, width, height),
                 Placement(translation_m=(-reach/2, 0., (start+grid-height)/2-rear)))
    shape = Boolean("difference", shell.base, (*shell.tools, port))
    body = Body("shield_wall", shape, Placement(translation_m=(*center, rear)))
    result.append(Electrode(body, "grounded_shield"))
    result.append(_plate("shield_rear_cap", "grounded_shield", center, rear-wall, outer, wall))
    return tuple(result)
