"""Optional STEP projection from SI electrode bodies using CadQuery."""

from pathlib import Path

import numpy as np


def placed_solids(instrument):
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
    for instance, component, pose in instrument.instances:
        transform = gp_Trsf()
        values = np.column_stack((pose.rotation, 1000*pose.translation_m))
        transform.SetValues(*values.flatten())
        location = cq.Location(transform)
        for body in component.electrodes:
            key = (instance, body.name)
            if key in placed:
                raise ValueError(f"实体名称重复 {key}")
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
            if not shape.isValid() or len(shape.Solids()) != 1:
                raise ValueError(f"无效或多体电极 {key}")
            placed[key] = shape.moved(location)
    return placed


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


def export_step(instrument, path, *, allow_interference=False):
    """Write one assembly STEP with independent named parts. Existing paths are rejected."""
    return _export_solids(instrument.name, placed_solids(instrument), path, allow_interference)


def _export_solids(name, solids, path, allow_interference=False):
    import cadquery as cq

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if not solids:
        raise ValueError("STEP 至少需要一个有体积的电极")
    if any(not shape.isValid() or len(shape.Solids()) != 1 for shape in solids.values()):
        raise ValueError("STEP 每个标识必须对应一个有效连通实体")
    if not allow_interference and geometry_relations(solids, cross_instance_only=False)[0]:
        raise ValueError("实体相交，不能导出为合法方案")
    assembly = cq.Assembly(name=name)
    for (instance, part), shape in solids.items():
        assembly.add(shape, name=f"{instance}__{part}")
    assembly.export(str(path))
    return path


def cold_read(path, instrument, *, atol_m=1e-8, atol_m3=1e-12):
    """Reopen STEP and compare individual solids in world coordinates with the SI design."""
    return _cold_read_solids(path, placed_solids(instrument), atol_m=atol_m, atol_m3=atol_m3)


def _cold_read_solids(path, expected, *, atol_m=1e-8, atol_m3=1e-12):
    import cadquery as cq

    actual = cq.importers.importStep(str(path)).solids().vals()
    if len(actual) != len(expected):
        raise ValueError(f"STEP 实体数 {len(actual)} 与模型 {len(expected)} 不符")

    def bounds(shape):
        b = shape.BoundingBox()
        return np.array([b.xmin, b.ymin, b.zmin, b.xmax, b.ymax, b.zmax])*1e-3

    matched = {}
    for name, shape in expected.items():
        for i, item in enumerate(actual):
            if (item.isValid() and np.allclose(bounds(shape), bounds(item), rtol=0, atol=atol_m)
                    and abs(shape.Volume()-item.Volume())*1e-9 <= atol_m3):
                # Bounds and volume alone do not rule out a filled or displaced hole.
                extra = shape.cut(item).Volume() + item.cut(shape).Volume()
                if extra*1e-9 <= atol_m3:
                    matched[name] = actual.pop(i)
                    break
        else:
            raise ValueError(f"STEP 未找到同位置、同体积且同布尔体的实体 {name}")
    return matched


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
    return {("gun", "filament"): filament, ("gun", "wehnelt"): cup, ("gun", "anode"): anode}


def _ei_solids(tube):
    parts = {
        ("ei", name): _cylinder(tube.bore_radius_m, low, high).cut(
            _cylinder(tube.aperture_radius_m, low - tube.overshoot_m, high + tube.overshoot_m)
        ) for name, (low, high) in tube.electrode_spans_m.items()
    }
    release = _cylinder(tube.release_radius_m, tube.release_start_m,
                        tube.release_start_m + tube.release_length_m)
    gas = _cylinder(tube.bore_radius_m, -tube.thickness_m, tube.length_m + tube.thickness_m)
    gas = gas.cut(*parts.values(), release)
    parts[("ei", "gas")] = gas
    parts[("ei", "release_volume")] = release
    return parts


def _check_through_aperture(shape, low, high, radius):
    probe = _cylinder(0.999 * radius, low, high)
    if shape.intersect(probe).Volume() > 1e-9:
        raise ValueError("Aperture does not pass through the conductor.")
    if shape.intersect(_cylinder(1.001 * radius, low, high)).Volume() <= 1e-9:
        raise ValueError("Aperture admits a gauge larger than the SI radius.")


def export_electron_gun_step(gun, path):
    return _export_solids("transverse_wehnelt", _gun_solids(gun), path)


def cold_read_electron_gun(path, gun):
    """Check all three conductors, axial aperture gauges and the swept wire centerline."""
    g = gun.geometry
    parts = _cold_read_solids(path, _gun_solids(gun), atol_m3=1e-15)
    filament, cup, anode = (parts["gun", name] for name in ("filament", "wehnelt", "anode"))
    penetration, contacts, minimum = geometry_relations(parts, cross_instance_only=False)
    if penetration or contacts or any(len(shape.Solids()) != 1 for shape in parts.values()):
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


def export_ei_tube_step(tube, path):
    return _export_solids("apertured_ei_tube", _ei_solids(tube), path)


def cold_read_ei_tube(path, tube):
    """Verify bores and the placement and separation of the two gas regions."""
    parts = _cold_read_solids(path, _ei_solids(tube), atol_m3=1e-15)
    for name, (low, high) in tube.electrode_spans_m.items():
        _check_through_aperture(parts["ei", name], low, high, tube.aperture_radius_m)
    electrodes = [parts["ei", name] for name in tube.electrode_spans_m]
    if electrodes[0].distance(electrodes[1]) <= 0 or any(len(p.Solids()) != 1 for p in parts.values()):
        raise ValueError("Electrodes and gas regions must be individually connected.")
    gas, release = parts["ei", "gas"], parts["ei", "release_volume"]
    if gas.intersect(release).Volume() > 1e-9:
        raise ValueError("Release and background volumes overlap.")
    return {"electrodes": len(electrodes), "aperture_radius_m": tube.aperture_radius_m,
            "electrode_gap_m": electrodes[0].distance(electrodes[1]) * 1e-3,
            "release_volume_m3": release.Volume() * 1e-9}
