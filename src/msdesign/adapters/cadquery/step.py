"""Build placed conductors for STEP exchange or an explicitly requested mesh."""

import numpy as np

from ...geometry.layout import Instance, Layout
from .exchange import read_step, write_step, write_simion_meshes


def _layout(design):
    if isinstance(design, Instance):
        return Layout(design.name, (design,))
    return design


def placed_solids(layout):
    import cadquery as cq
    from OCP.gp import gp_Trsf

    def profile(z, height, shape, center):
        work = cq.Workplane("XY", origin=(*center, z))
        if isinstance(shape, tuple):
            work = work.rect(*(2*x for x in shape))
        else:
            work = work.circle(shape)
        return work.extrude(height).val()

    placed = {}
    for part in _layout(layout).instances:
        pose = part.placement
        transform = gp_Trsf()
        values = np.column_stack((pose.rotation, 1000*pose.translation_m))
        transform.SetValues(*values.flatten())
        location = cq.Location(transform)
        for body in part.electrodes:
            key = (part.name, body.name)
            z = body.z_min_m*1000
            length = (body.z_max_m-body.z_min_m)*1000
            center = tuple(value*1000 for value in body.center_m)

            def scaled(shape):
                return tuple(value*1000 for value in shape) if isinstance(shape, tuple) else shape*1000

            shape = profile(z, length, scaled(body.outer), center)
            if body.inner is not None:
                shape = shape.cut(profile(z-1, length+2, scaled(body.inner), center))
            for origin, size in body.cuts_m:
                cutter = cq.Workplane("XY", origin=tuple(1000*x for x in origin))
                shape = shape.cut(cutter.box(*(1000*x for x in size)).val())
            placed[key] = shape.moved(location)
    return _checked_solids(placed)


def geometry_relations(solids, *, distance_m=1e-8, volume_m3=1e-15, cross_instance_only=True):
    """Measure penetrating volume, zero-gap contact and minimum positive gap."""
    penetrations, contacts, minimum = {}, [], None
    entries = list(solids.items())
    for i, (left_name, left) in enumerate(entries):
        for right_name, right in entries[i+1:]:
            if cross_instance_only and left_name[0] == right_name[0]:
                continue
            pair = (left_name, right_name)
            gap = left.distance(right)*1e-3
            if gap <= distance_m:
                overlap = left.intersect(right).Volume()*1e-9
                if overlap > volume_m3:
                    penetrations[pair] = overlap
                else:
                    contacts.append(pair)
            elif minimum is None or gap < minimum[0]:
                minimum = (gap, pair)
    return penetrations, contacts, minimum


def _groups(layout):
    return {(part.name, e.name): e.group for part in _layout(layout).instances for e in part.electrodes}


def export_step(layout, path, *, mode="assembly"):
    """Export a Layout or one Instance in its given frame."""
    return _export_solids(layout.name, placed_solids(layout), path, mode=mode, groups=_groups(layout))


def _checked_solids(solids):
    if not solids:
        raise ValueError("导出需要至少一个有效实体")
    for key, shape in solids.items():
        if not shape.isValid() or len(shape.Solids()) != 1:
            raise ValueError(f"无效或多体电极 {key}")
    return solids


def _reject_interference(solids):
    if geometry_relations(solids, cross_instance_only=False)[0]:
        raise ValueError("实体相交，不能导出为合法方案")


def export_simion_stl(layout, directory, *, deflection_m, angle_rad):
    """Create an optional, numbered SL Tools input, without invoking SIMION."""
    solids = placed_solids(layout)
    _reject_interference(solids)
    return write_simion_meshes(directory, layout.name, solids, _groups(layout),
                               deflection_m=deflection_m, angle_rad=angle_rad)


def _export_solids(name, solids, path, *, mode, groups):
    _reject_interference(solids)
    return write_step(path, name, solids, groups, mode=mode)


def cold_read(path, layout, *, atol_m=1e-8, atol_m3=1e-12):
    """Check all named members against the supplied layout or instance."""
    return read_step(path, layout.name, placed_solids(layout), _groups(layout),
                     atol_m=atol_m, atol_m3=atol_m3)


def _cylinder(radius_m, start_m, stop_m):
    import cadquery as cq

    return cq.Solid.makeCylinder(radius_m * 1000, (stop_m - start_m) * 1000,
                                 cq.Vector(0, 0, start_m * 1000))


def _rim_chamfer(shape, radius_faces_m, chamfer_m):
    edges = [edge for edge in shape.Edges() if edge.geomType() == "CIRCLE" and any(
        abs(edge.radius() - radius * 1000) < 1e-7
        and abs(edge.Center().z - z * 1000) < 1e-7 for radius, z in radius_faces_m
    )]
    if len(edges) != len(radius_faces_m):
        raise ValueError("Could not identify all electrode chamfer rims.")
    return shape.chamfer(chamfer_m * 1000, None, edges)


def _gun_solids(gun):
    import cadquery as cq

    g = gun.geometry
    bottom, ceiling, top, anode_bottom, anode_top = g.axial_faces_m
    extra = g.tool_overshoot_m
    cup = _cylinder(g.wehnelt_radius_m, bottom, top).cut(
        _cylinder(g.cavity_radius_m, bottom - extra, ceiling),
        _cylinder(g.wehnelt_aperture_m, ceiling - extra, top + extra),
    )
    cup = _rim_chamfer(cup, ((g.wehnelt_radius_m, bottom), (g.wehnelt_radius_m, top),
                             (g.wehnelt_aperture_m, ceiling), (g.wehnelt_aperture_m, top)), g.chamfer_m)
    anode = _cylinder(g.anode_radius_m, anode_bottom, anode_top).cut(
        _cylinder(g.anode_aperture_m, anode_bottom - extra, anode_top + extra)
    )
    anode = _rim_chamfer(anode, tuple((radius, z) for radius in (g.anode_radius_m, g.anode_aperture_m)
                                      for z in (anode_bottom, anode_top)), g.chamfer_m)
    pitch, radius = g.pitch_m * 1000, g.coil_radius_m * 1000
    helix = cq.Wire.makeHelix(pitch, pitch * g.turns, radius)
    tangent = (0, radius, pitch / (2 * np.pi))
    plane = cq.Plane(origin=(radius, 0, 0), xDir=(1, 0, 0), normal=tangent)
    filament = cq.Workplane(plane).circle(g.wire_radius_m * 1000).sweep(helix, isFrenet=True).val()
    filament = filament.rotate((0, 0, 0), (0, 0, 1), -180 * g.turns)
    filament = filament.rotate((0, 0, 0), (1, 1, 1), 120)
    filament = filament.translate((-pitch * g.turns / 2, 0, g.center_z_m * 1000))
    return _checked_solids({("gun", "filament"): filament, ("gun", "wehnelt"): cup, ("gun", "anode"): anode})


def _check_through_aperture(shape, low, high, radius):
    probe = _cylinder(0.999 * radius, low, high)
    if shape.intersect(probe).Volume() > 1e-9:
        raise ValueError("Aperture does not pass through the conductor.")
    if shape.intersect(_cylinder(1.001 * radius, low, high)).Volume() <= 1e-9:
        raise ValueError("Aperture admits a gauge larger than the SI radius.")


def export_electron_gun_step(gun, path, *, mode="assembly"):
    solids = _gun_solids(gun)
    return _export_solids("transverse_wehnelt", solids, path, mode=mode, groups={k: k[1] for k in solids})


def cold_read_electron_gun(path, gun):
    """Check all three conductors, axial aperture gauges and the swept wire centerline."""
    g = gun.geometry
    solids = _gun_solids(gun)
    parts = read_step(path, "transverse_wehnelt", solids, {k: k[1] for k in solids}, atol_m3=1e-15)
    filament, cup, anode = (parts["gun", name] for name in ("filament", "wehnelt", "anode"))
    penetration, contacts, minimum = geometry_relations(parts, cross_instance_only=False)
    if penetration or contacts:
        raise ValueError("Gun conductors must be connected individually and separated from each other.")
    bottom, _, top, anode_bottom, anode_top = g.axial_faces_m
    _check_through_aperture(cup, bottom, top, g.wehnelt_aperture_m)
    _check_through_aperture(anode, anode_bottom, anode_top, g.anode_aperture_m)
    for turn in range(g.turns):
        for fraction in (0.25, 0.75):
            right = gun.geometry.filament_center_m(turn + fraction)
            left = gun.geometry.filament_center_m(turn + fraction, handedness=-1)
            if not filament.isInside(tuple(x * 1000 for x in right)) or filament.isInside(
                tuple(x * 1000 for x in left)
            ):
                raise ValueError("Filament does not follow the expected right-handed turns.")
    return {
        "conductors": len(parts), "turns": g.turns, "handedness": "right",
        "minimum_conductor_gap_m": minimum[0],
        "filament_to_wehnelt_gap_m": filament.distance(cup) * 1e-3,
        "wehnelt_to_anode_gap_m": cup.distance(anode) * 1e-3,
    }
