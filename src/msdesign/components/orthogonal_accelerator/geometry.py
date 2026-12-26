"""Local planar electrodes of the orthogonal accelerator. Dimensions in metres."""
from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement, YZ_TO_X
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


def shielded_plates(design, names):
    """Build all metal around the same local axis. The side port admits a beam along +X."""
    center, plate = design.center_m, design.plate_size_m
    start, grid = design.edges_m[:2]
    back = start - design.repeller_thickness_m
    result = [_plate("repeller", "repeller", center, back, plate, design.repeller_thickness_m)]
    thickness = design.ring_thickness_m
    end = design.edges_m[-1] - design.shield_setback_m
    if design.ring_centers_m:
        sizes = {name: (t, opening) for name, t, opening in design.ring_sizes_m}
        if len(sizes) == len(names) and all(opening is not None for _, opening in sizes.values()):
            # The common opening still bounds every ideal grid and the first-zone diagnostic.
            bored(_solid(plate, thickness), _solid(design.aperture_size_m, thickness))
        previous = grid
        for name, z in zip(names, design.ring_centers_m, strict=True):
            t, opening = sizes.get(name, (None, None))
            t = thickness if t is None else t
            low, high = z-t/2, z+t/2
            if low <= previous or high >= end or any(low <= e <= high for e in design.edges_m[2:-1]):
                raise ValueError("Independent OA rings must clear one another, the grids and the shield rim")
            previous = high
            result.append(_plate(name, name, center, low, plate, t,
                                 design.aperture_size_m if opening is None else opening))
    else:
        if grid+thickness >= min(design.edges_m[2], end):
            raise ValueError("Specify clearance after the first ring")
        result.append(_plate("ring1", "intermediate_grid_1", center, grid, plate, thickness,
                             design.aperture_size_m))

    gap, wall = design.shield_gap_m, design.shield_thickness_m
    inner = tuple(side + 2*gap for side in plate)
    outer = tuple(side + 2*wall for side in inner)
    rear = back - gap
    length = end - rear
    shell = bored(_solid(outer, length), _solid(inner, length))
    # Cut from outside to the axis. A wall-thick tool leaves metal at the sides of a curved port.
    reach = outer[0]/2 + wall
    cutter = _solid(design.port_size_m, reach)
    if design.port_size_m[0] >= inner[-1] or design.port_size_m[-1] >= grid-start:
        raise ValueError("The OA side port must fit inside the shield width and first gap")
    entrance = Placement(YZ_TO_X, (center[0]-outer[0]/2, center[1], (start+grid)/2))
    port = Moved(cutter, Placement(entrance.rotation, (-reach, 0., entrance.translation_m[2]-rear)))
    shape = Boolean("difference", shell.base, (*shell.tools, port))
    body = Body("shield_wall", shape, Placement(translation_m=(*center, rear)))
    result.append(Electrode(body, "grounded_shield"))
    result.append(_plate("shield_rear_cap", "grounded_shield", center, rear-wall, outer, wall))
    return tuple(result), entrance
