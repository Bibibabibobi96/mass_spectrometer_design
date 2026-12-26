"""Local planar electrodes of the orthogonal accelerator. Dimensions in metres."""
from math import sqrt

from ...geometry.electrodes import Body, Electrode
from ...geometry.placement import Placement, YZ_TO_X
from ...geometry.solids import Boolean, Moved, bored
from ...geometry.stack import plate as _solid, rim_m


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
    for _, size in design.grid_sizes_m:
        bored(_solid(plate, thickness), _solid(size, thickness))
    end = design.edges_m[-1] - design.shield_setback_m
    if design.ring_centers_m:
        sizes = {name: (t, opening) for name, t, opening in design.ring_sizes_m}
        if len(sizes) == len(names) and all(opening is not None for _, opening in sizes.values()):
            # The common opening still defines the first-zone diagnostic.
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
        grid_size = dict(design.grid_sizes_m).get("intermediate_grid_1")
        if grid_size is not None and rim_m(_solid(design.aperture_size_m, thickness), _solid(grid_size, thickness)) < 0:
            raise ValueError("The first grid must fit its physical frame")
        result.append(_plate("ring1", "intermediate_grid_1", center, grid, plate, thickness,
                             design.aperture_size_m))

    gap, wall = design.shield_gap_m, design.shield_thickness_m
    inner = tuple(side + 2*c for side, c in zip(plate, (gap, design.shield_y_gap_m or gap)))
    outer = tuple(side + 2*wall for side in inner)
    rear = back - design.rear_gap_m
    length = end - rear
    shell = bored(_solid(outer, length), _solid(inner, length))
    # Cut from outside to the axis. A wall-thick tool leaves metal at the sides of a curved port.
    reach = outer[0]/2 + wall
    cutter = _solid(design.port_size_m, reach)
    y, z = design.port_offset_m
    if design.port_size_m[0]+2*abs(y) >= inner[-1] or design.port_size_m[-1]+2*abs(z) >= grid-start:
        raise ValueError("The OA side port must fit inside the shield width and first gap")
    side = outer[0]/2 if len(outer) == 2 else sqrt((outer[0]/2)**2-y*y)
    entrance = Placement(YZ_TO_X, (center[0]-side, center[1]+y, (start+grid)/2+z))
    port = Moved(cutter, Placement(entrance.rotation, (-reach, y, entrance.translation_m[2]-rear)))
    shape = Boolean("difference", shell.base, (*shell.tools, port))
    body = Body("shield_wall", shape, Placement(translation_m=(*center, rear)))
    result.append(Electrode(body, "grounded_shield"))
    cap = design.rear_thickness_m
    result.append(_plate("shield_rear_cap", "grounded_shield", center, rear-cap, outer, cap))
    return tuple(result), entrance
