from dataclasses import replace
import json
from math import pi

import numpy as np
import pytest

from msdesign.adapters.comsol.geometry import projection
from msdesign.adapters.simion.grid import project_grid
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.assemblies.designs.coaxial_oa_tof import coaxial_design
from msdesign.geometry.curves import Arc, BSplineCurve, Helix, Line, Path, Polynomial, bezier_spans, polyline_m
from msdesign.geometry.electrodes import Body, Electrode, ElectrodeSet
from msdesign.geometry.layout import Instance, Layout
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane, check_connection
from msdesign.geometry.solids import (
    Boolean, Box, ConvexPolyhedron, Cylinder, EllipticCylinder, ExactSolid, Extrude, Frustum, Moved, bored,
    straight_meridian,
)
from msdesign.tracing import trace_axial
from research.oa_time_focus.run import demonstration


def test_geometry_snapshots_nested_dimensions_and_rejects_bad_profiles():
    center, widths, cut = [0., 0.], [.004, .003], [[0., 0., .005], [.001]*3]
    tool = Moved(Box(*cut[1]), Placement(translation_m=[0., 0., .0045]))
    body = Body("body", Boolean("difference", Box(.008, .006, .01), (tool,)))
    plane = ObservationPlane.axial("grid", .01, center_xy_m=center, half_widths_m=widths)
    center[0] = widths[1] = cut[0][0] = .02
    assert body.contains((.002, 0., .005)) and not body.contains((0., 0., .005))
    rod = Body("rod", Cylinder(.0005, .002), Placement(translation_m=(.0015, 0., -.0025)))
    # A sampled ray can enter a physical rod before the backend reports a collision.
    ray = np.array([[x, .000375, -.0015] for x in (0., .001, .00125, .0015)])
    np.testing.assert_array_equal(rod.contains(ray), [False, False, True, True])
    assert not rod.contains((.001, 0., -.0015))
    assert not body.contains([[0., 0., .005], [.004, 0., .005]]).any()
    assert plane.in_aperture((.002, 0., .01)) and not plane.in_aperture((0., .004, .01))
    for bad in (None, False, np.nan, 0.):
        with pytest.raises(ValueError):
            Cylinder(bad, .01)
    with pytest.raises(ValueError):
        bored(body.shape.base, Cylinder(.003, .01))
    with pytest.raises(ValueError):
        bored(Cylinder(.005, .01), Box(.006, .008, .01))
    with pytest.raises(ValueError):
        Electrode(body, "")
    with pytest.raises(TypeError):
        Extrude(body, .002)
    rotation = np.eye(3)
    pose = Placement(rotation, [0, 0, 0])
    rotation[0, 0] = -1
    assert pose == Placement() and pose != Placement(translation_m=[1e-14, 0, 0])
    assert pose.position([1, 2, 3]).tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        pose.rotation.setflags(write=True)


@pytest.mark.parametrize("plate", [(.014, .010), (.014,)])
@pytest.mark.parametrize("aperture", [(.008, .006), (.008,)])
@pytest.mark.parametrize("port", [(.010, .001), (.004,)])
def test_oa_aperture_drives_ring_grid_and_native_inputs(plate, aperture, port):
    oa = coaxial_design(plate_size_m=plate, aperture_size_m=aperture, port_size_m=port,
                        shield_gap_m=.0015, shield_thickness_m=.001).accelerator
    assert oa.frames["entrance"].translation_m == pytest.approx((-.0095, 0., .0025))
    assert oa.frames["entrance"].vector((0., 0., 1.)) == pytest.approx((1., 0., 0.))
    assembly = Assembly((Mount("oa", oa),))
    electrodes, _ = assembly.electrical("accelerator")
    grids = assembly.ideal_grids
    projected, _ = projection(electrodes, ideal_grids=grids)
    area = pi*.004**2 if len(aperture) == 1 else .008*.006
    outer = pi*.007**2 if len(plate) == 1 else .014*.010
    assert projected["b1.volume"] == pytest.approx((outer-area)*oa.ring_thickness_m)
    assert projected["g0.area"] == pytest.approx(area)
    assert projected["g0.shape"] == ("Circle" if len(aperture) == 1 else "Rectangle")
    assert projected["b2.2.shape"] == ("Cylinder" if len(port) == 1 else "Block")
    assert (projected["b2.2.rx"], projected["b2.2.ry"]) == (port[0]/2, port[-1]/2)
    ring, wall, cap = oa.bodies[1:]
    for index, axis in enumerate(("rx", "ry")):
        half = plate[index % len(plate)]/2
        assert projected[f"b2.1.{axis}"] == pytest.approx(half+.0015)
        assert projected[f"b2.0.{axis}"] == projected[f"b3.{axis}"] == pytest.approx(half+.0025)
    assert type(wall.shape.base) is type(wall.shape.tools[0]) is type(cap.shape) is type(ring.shape.base)
    assert cap.bounds_m[1][2] == pytest.approx(-.0025)
    assert wall.bounds_m[1][2] == pytest.approx(.018)
    assert ("oa", "grounded_shield") not in assembly.wiring().inputs
    for x, y, inside in ((0., .0035, len(aperture) == 1), (.0035, .0025, len(aperture) == 2)):
        assert ring.contains((x, y, .00525)) != inside
        assert all(g.plane.in_aperture((x, y, g.plane.z_m)) == inside for g in grids)
    if len(plate) != len(aperture):
        assert straight_meridian(ring.shape) is None
        with pytest.raises(ValueError, match="Continuous intersection"):
            _ = ring.faces
    grid = project_grid(electrodes, ideal_grids=grids, required_bores=assembly.required_bores)
    assert grid.open_bores["oa", "ring1"] > 0
    # Off center, a wall-thick tangent cut would leave a lip in the cylindrical port.
    offset = .0015 if len(port) == 1 else .0045
    x, y, z = np.rint((np.array([0., offset, .0025])-grid.origin_m)/grid.pitch_m).astype(int)
    assert not grid.nodes[:x, y, z].any()
    ground = grid.groups["oa", "grounded_shield"]
    # At (+1.5, +1.5) mm a 4 mm diameter must retain metal inside its bounding square.
    assert ground in grid.nodes[x:, y, z] and ground in grid.nodes[:x, y, z+3]
    radius = np.sqrt(.009**2-offset**2) if len(plate) == 1 else .009
    assert not wall.contains((-radius, offset, .0025))
    assert wall.contains((radius, offset, .0025)) and wall.contains((-radius, offset, .004))


@pytest.mark.parametrize("plate", [(.012, .012), (.012,)])
@pytest.mark.parametrize("port", [(.003, .0002), (.0002,)])
def test_side_port_on_a_sleeve_must_reach_an_open_row(plate, port):
    from msdesign.adapters.simion.geometry import native_gem

    oa = coaxial_design(plate_size_m=plate, port_size_m=port, port_offset_m=(.001, .00025)).accelerator
    wall = next(e for e in oa.electrodes if e.body.name == "shield_wall")
    geometry = ElectrodeSet.local("oa", [wall])
    options = dict(origin_m=(-.01, -.01, -.005), extent_m=(.02, .02, .03), surface="none", ideal_grids=())
    with pytest.raises(ValueError, match="shield_wall"):
        project_grid(geometry, pitch_m=.0005)
    with pytest.raises(ValueError, match="shield_wall"):
        native_gem(geometry, pitch_m=.0005, **options)
    native_gem(geometry, pitch_m=(.0005, .0005, .00025), **options)


def test_native_delivery_checks_required_axis_even_with_curved_neighbours():
    from msdesign.adapters.simion.delivery import project_inputs
    from msdesign.components.electrostatic_deflector.sector import ElectricSector
    from msdesign.geometry.sector import SectorWindow

    ring = Electrode(Body("ring", bored(Cylinder(.003, .001), Cylinder(.001, .001))), "ring")
    arc = ElectricSector(SectorWindow(.006, .008, .002, pi/2), .001, "sphere")
    settings = dict(required_bores=(("a", "ring"),), drives=None, ideal_grids=(), surface="fractional",
                    pitch_m=.0005, origin_m=(-.012, -.012, -.005), extent_m=(.024, .024, .01),
                    deflection_m=1e-5, max_memory_bytes=1000)
    electrodes = [ring, *arc.electrodes]
    assert "revolve_zx" in project_inputs(ElectrodeSet.local("a", electrodes), **settings).gem
    plug = Electrode(Body("plug", Cylinder(.0005, .001)), "ring")
    with pytest.raises(ValueError, match="plug"):
        project_inputs(ElectrodeSet.local("a", [*electrodes, plug]), **settings)


def test_curved_slotted_blade_with_oa_ideal_grids():
    from msdesign.adapters.simion.delivery import project_inputs
    from msdesign.components.ion_processor import ElectrodeChange, two_pressure_design
    from msdesign.components.orthogonal_accelerator import ShieldedAccelerator

    ip = replace(two_pressure_design(), high_m=.010, low_m=.014, extraction_offset_m=.001,
                 changes=(ElectrodeChange("pull", .0002),))
    oa = ShieldedAccelerator(edges_m=(0., .002, .004), plate_size_m=(.008, .006), aperture_size_m=(.004,))
    pair = Assembly((Mount("ip", ip), Mount("oa", oa, Placement(translation_m=(ip.low_m+.008, 0., 0.)))))
    electrodes, _ = pair.electrical("unit")
    grids = pair.ideal_grids
    settings, _ = projection(electrodes, ideal_grids=grids)
    index = next(i for i, (_, e) in enumerate(electrodes.members) if e.body.name == "pull")
    assert settings[f"b{index}.shape"] == "Difference" and settings[f"b{index}.0.shape"] == "Extrude"
    assert settings[f"b{index}.x"] == pytest.approx(ip.low_m/2)
    assert settings[f"b{index}.1.x"] == pytest.approx(ip.extraction_offset_m)
    grid = project_inputs(electrodes, ideal_grids=grids, required_bores=pair.required_bores, drives=None,
                          origin_m=(ip.hp_start_m-.002, -.006, -.005), extent_m=(.042, .012, .011), pitch_m=.0001,
                          deflection_m=1.e-6, surface="none", max_memory_bytes=None)
    metal = grid.groups["ip", "E05"]
    assert grid.open_bores["ip", "pull"] > 0
    trap = pair.frame("ip", "trap").translation_m
    assert trap == pytest.approx((.008, 0., 0.))
    x, y, z = np.rint((trap+[0., ip.aperture_m, 0.]-grid.origin_m)/grid.pitch_m).astype(int)
    # At z=0.8 mm the pull blade spans y=2.128 to 2.628 mm. The shifted slit must remain open.
    assert list(grid.nodes[x, y:y+8, z+8]) == [0, 0, metal, metal, metal, metal, metal, 0]
    assert not grid.nodes[x, y:y+8, z].any()
    # These two points change sides of the cut when its centre moves by 1 mm.
    assert grid.nodes[x-45, y, z] == metal and grid.nodes[x+35, y, z] == 0
    assert len(grid.grid_counts) == 2
    # A through-slot in a second wall must survive even without any ideal grids.
    narrow = Assembly((Mount("ip", replace(ip, shield_slit_m=(.008, .00005))),))
    body, _ = narrow.electrical("unit")
    options = dict(ideal_grids=(), required_bores=(), drives=None, origin_m=(-.012, -.006, -.00495),
                   extent_m=(.03, .012, .011), deflection_m=1.e-6, surface="fractional", max_memory_bytes=None)
    with pytest.raises(ValueError, match="low_shield"):
        project_inputs(body, pitch_m=.0001, **options)
    project_inputs(body, pitch_m=(.0001, .0001, .00005), **options)


def test_oa_rejects_invalid_dimensions_and_no_clearance():
    oa = coaxial_design(plate_size_m=(.014,)).accelerator
    for bad in ((), (.007,)*3, (.014,), (-.008, .006), (.012, .009)):
        with pytest.raises(ValueError):
            replace(oa, aperture_size_m=bad)
    with pytest.raises(ValueError, match="clearance"):
        replace(oa, ring_thickness_m=.005)
    for edits in (dict(shield_gap_m=0.), dict(shield_thickness_m=-.001), dict(shield_setback_m=.019),
                  dict(port_size_m=(.016, .001)), dict(port_size_m=(.005,)), dict(port_size_m=()),
                  dict(port_size_m=(0.,)), dict(port_size_m=(.001,)*3), dict(ring_centers_m=(.007, .0072))):
        with pytest.raises(ValueError):
            replace(oa, **edits)


def test_named_ring_overrides_change_local_metal_only():
    from msdesign.components.ion_mirror.gridded import GriddedMirror
    from msdesign.physics.parameters import parameters, updated_inputs

    oa = coaxial_design(ring_centers_m=(.007, .013), center_m=(.002, -.001)).accelerator
    assert oa.frames["entrance"].translation_m == pytest.approx((-.006, -.001, .0025))
    section = oa.measurement_sites["stage", "repeller", "intermediate_grid_1"]
    assert section.frame.translation_m == pytest.approx((.002, -.001, .0025))
    mirror = GriddedMirror(stages_m=(.012, .014), bore_radius_m=.003, ring_radius_m=.005,
                           ring_thickness_m=.001, ring_counts=(1, 1))
    assert mirror.frames["midgrid_1"].translation_m[2] == pytest.approx(.012)
    assert mirror.frames["backplate"].translation_m[2] == pytest.approx(.026)
    for model, name, t, opening, area, center in (
            (oa, "ring_0001", .001, (.006,), .012**2-pi*.003**2, .007),
            (mirror, "stage2_ring_1", .0005, .002, pi*(.005**2-.002**2), .019)):
        variant = updated_inputs(model, {"ring_sizes_m": ((name, t, opening),)})
        assert variant.ideal_grids == model.ideal_grids
        assert variant.wiring("unit").rows == model.wiring("unit").rows
        assert variant.electrodes[0] == model.electrodes[0] and variant.electrodes[2] == model.electrodes[2]
        assembly = Assembly((Mount("unit", variant),))
        electrodes, _ = assembly.electrical("rings")
        projected, _ = projection(electrodes, ideal_grids=assembly.ideal_grids)
        assert projected["b1.volume"] == pytest.approx(area*t)
        assert projected["b1.z"] == pytest.approx(center-t/2)
        grid = project_grid(electrodes, ideal_grids=assembly.ideal_grids, required_bores=assembly.required_bores)
        assert grid.open_bores["unit", name] > 0
        for rows in ((("unknown", t, None),), ((name, t, None),)*2, ((name, None, None),), ((name, .016, None),)):
            with pytest.raises(ValueError):
                replace(model, ring_sizes_m=rows)
    assert variant.refinements(divisions=5, fringe_m=0.)[1].target.spacing_m[0] == pytest.approx(.0001)
    covered = replace(oa, ring_sizes_m=(("ring_0002", .001, None), ("ring_0001", .0005, None)))
    assert covered.ring_sizes_m[0][0] == "ring_0001"
    assert "ring_thickness_m" not in {k for k, _, _ in parameters(covered)}
    with pytest.raises(ValueError, match="Inactive"):
        updated_inputs(covered, {"ring_thickness_m": .0007})
    with pytest.raises(ValueError, match="Bore"):
        replace(oa, aperture_size_m=(.02,), ring_sizes_m=(("ring_0001", None, (.004,)),
                                                         ("ring_0002", None, (.005,))))


def test_oa_port_offsets_follow_the_installed_wall_and_rings_keep_identity():
    from msdesign.components.orthogonal_accelerator import ShieldedAccelerator
    from msdesign.physics.parameters import updated_inputs
    oa = ShieldedAccelerator(edges_m=(0., .005, .020), port_offset_m=(.002, .0005),
                             shield_y_gap_m=.002, rear_gap_m=.003, rear_thickness_m=.0015,
                             ring_centers_m=(.009, .014), ring_sizes_m=(("ring_0002", .0001, None),),
                             grid_sizes_m=(("exit_grid", (.006,)),))
    assert oa.entrance.translation_m == pytest.approx((-.008, .002, .003))
    assert oa.bodies[-1].bounds_m[0] == pytest.approx((-.008, -.009, -.0055))
    assert oa.ideal_grids[-1].plane.radius_m == .003
    assert oa.refinements(divisions=10, fringe_m=0.)[-1].target.spacing_m[0] == pytest.approx(.00001)
    with pytest.raises(ValueError, match="ring key"):
        replace(oa, ring_centers_m=(.006, .009, .014))
    inserted = replace(oa, ring_centers_m=(.006, .009, .014), ring_keys=("inlet", *oa.ring_keys))
    assert inserted.bodies[3] == oa.bodies[2]
    circular = updated_inputs(oa, {"plate_size_m": (.014,), "shield_y_gap_m": None})
    x, y, z = circular.entrance.translation_m
    assert np.hypot(x, y) == pytest.approx(.009)
    assert not circular.bodies[-2].contains((x+.0005, y, z))
    assert circular.bodies[-2].contains((-x-.0005, y, z))
    with pytest.raises(ValueError, match="port"):
        replace(oa, port_offset_m=(0., .002))


def test_mirror_ring_spacing_voltage_taps_and_backplate_are_distinct():
    from msdesign.assemblies.assembly import geometry_only
    from msdesign.components.ion_mirror.gridded import GriddedMirror
    from msdesign.components.ion_mirror.gridded.focusing import turn_voltage_v
    from msdesign.physics import ion
    mirror = GriddedMirror(stages_m=(.02,), bore_sides_m=(.006, .004), ring_sides_m=(.012, .009),
                            ring_thickness_m=.001, ring_counts=(3,), ring_keys=("a", "b", "c"),
                            ring_positions_m=(("a", .003), ("b", .009)), dividers=(("b", .4), ("c", None)),
                            backplate_thickness_m=.002, backplate_size_m=(.014, .011),
                            grid_sizes_m=(("entry_grid", (.005, .003)),))
    assert mirror.planes[0].half_widths_m == (.0025, .0015)
    assert mirror.backplate.half_widths_m == (.007, .0055)
    assert mirror.electrodes[-1] == replace(mirror, ring_thickness_m=.0015).electrodes[-1]
    assert mirror.electrodes[1].body.bounds_m[0][2] == pytest.approx(.0085)
    assert mirror.refinements(divisions=5, fringe_m=0.)[0].region.high_m == pytest.approx((.007, .0055, .022))
    local = Assembly((Mount("mirror", mirror),))
    table = local.wiring().bind({("mirror", k): v for k, v in mirror.static_drives((0., 200., 77.)).items()})
    assert [table.voltages_v(0.)["mirror", k] for k in mirror.ring_keys] == pytest.approx((30., 80., 77.))
    with pytest.raises(ValueError, match="ideal"):
        mirror.field(mirror.static_drives((0., 200., 77.)))
    with pytest.raises(ValueError, match="ideal"):
        turn_voltage_v(mirror, ion(100., 1), energy_v=100., preceding_v=(0.,), drift_m=.2)
    with pytest.raises(ValueError, match="Missing"):
        geometry_only(local).wiring()
    with pytest.raises(ValueError, match="clear"):
        replace(mirror, ring_positions_m=(("a", .0095),))
    assert replace(mirror, ring_positions_m=(("a", .004),)).electrodes[-1] == mirror.electrodes[-1]


def test_coaxial_accelerator_exit_tracks_only_the_selected_installations():
    device = coaxial_design()
    shifted = replace(device, accelerator=replace(device.accelerator, edges_m=(0., .005, .01, .022)))
    for name, frame, expected in (("mirror", "entrance", .122), ("detector", "active", .022)):
        assert shifted.assembly.frame(name, frame).translation_m[2] == pytest.approx(expected)
    fixed = replace(shifted, detector_placement=device.assembly.installed["detector"].placement)
    assert fixed.assembly.frame("detector", "active").translation_m[2] == .020


def test_repeated_design_has_independent_poses_electrodes_and_directed_planes():
    parent = Placement([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [.20, .04, 0])
    child = Placement([[1, 0, 0], [0, 0, -1], [0, 1, 0]], [.01, 0, -.02])
    pose = parent.compose(child)
    points = [[.01, .02, -.03], [-.04, .03, .02]]
    np.testing.assert_allclose(pose.position(points), parent.position(child.position(points)))
    np.testing.assert_allclose(pose.local_position(pose.position(points)), points)
    np.testing.assert_allclose(pose.local_vector(pose.vector(points)), points)
    for bad in ([0, 0], [1, 2, np.inf], [np.nan, 0, 1]):
        with pytest.raises(ValueError):
            pose.position(bad, allow_absent=True)
    with pytest.raises(ValueError):
        Placement(np.diag([-1, 1, 1]))

    device = coaxial_design()
    assert device.planes == device.layout.planes
    front = device.layout.instance("oa")
    other = replace(front, name="second", placement=pose)
    with pytest.raises(ValueError, match="(?i)pose"):
        Instance("bad", device.accelerator)
    with pytest.raises(ValueError, match="(?i)independent observation"):
        Instance("bad", planes=(device.accelerator,))
    layout = Layout("double", [front, other])
    section = Assembly((Mount("oa", device.accelerator), Mount("second", device.accelerator, pose)))
    pair = Assembly((Mount("A", section), Mount("B", section, parent))).layout("two channels")
    assert pair.instance("B/second").placement == parent.compose(pose)
    assert pair.instance("B/oa").electrodes is front.electrodes
    assert set(name for name, _ in pair.electrode_geometry.members) == {"A/oa", "B/oa", "A/second", "B/second"}
    slit = ObservationPlane.axial("slit", 0., half_widths_m=(.003, .001))
    turned = replace(slit, width_axis=(0., 1., 0.))
    limits = dict(position_tolerance_m=0., angular_tolerance_rad=0.)
    with pytest.raises(ValueError, match="(?i)first axis"):
        check_connection(slit, turned, align_width=True, **limits)
    with pytest.raises(ValueError, match="(?i)rays"):
        check_connection(slit, turned, clear_points_m=[(.002, 0., 0.)], **limits)
    check_connection(slit, turned, clear_points_m=[(.0005, .0005, 0.)], **limits)
    assert layout.containing(pose.position([0, 0, -.0005])) == (("second", "repeller"),)
    assert layout.containing([0, 0, -.0005]) == (("oa", "repeller"),)
    exit_plane = layout.planes[-1]
    assert exit_plane.key == ("second", "exit_grid")
    assert exit_plane.normal == (1, 0, 0)
    assert exit_plane.width_axis == (0, 1, 0)
    assert exit_plane.signed_distance_m(pose.position([0, 0, .021])) == pytest.approx(.001)
    with pytest.raises(ValueError, match="(?i)positive z"):
        _ = exit_plane.z_m
    with pytest.raises(ValueError, match="(?i)instance name"):
        Layout("double", [front, front])
    with pytest.raises(ValueError, match="(?i)electrode body"):
        bad = replace(front, electrodes=front.electrodes * 2)
        Layout("dup", [bad]).containing([0, 0, 0])
    with pytest.raises(ValueError, match="(?i)solid electrode"):
        Instance("bad", electrodes=(exit_plane,))
    for operation in (projection, project_grid):
        with pytest.raises(TypeError, match="ElectrodeSet"):
            operation(layout)
    placed = other.electrode_geometry
    params, _ = projection(placed)
    assert params["b0.angle"] == pytest.approx(120.)
    raster = project_grid(placed, pitch_m=.0005)
    assert raster.node_counts["second", "repeller"] > 0
    with pytest.raises(ValueError, match="(?i)displacement"):
        case, source = demonstration()
        shifted = replace(case, design=replace(case.design, mirror_placement=Placement(translation_m=[.001, 0, .12])))
        trace_axial(source, stop_s=60e-6, **shifted.axial_inputs())


def test_step_packages_keep_named_instances_and_simion_uses_placed_millimetres(tmp_path):
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import cold_read, export_step, export_stl, placed_solids, surface_meshes
    from msdesign.components.multipole import round_rods

    rods = round_rods(2, .004, .0045, .001, .009)
    one = Instance("first", electrodes=rods.electrodes)
    two = replace(one, name="second", placement=Placement(translation_m=(.05, .02, 0.)))
    layout = Layout("double", (one, two)).electrode_geometry
    solids = placed_solids(layout)
    meshes = list(surface_meshes(solids, deflection_m=1e-5, angle_rad=.2))
    assert [key for key, _, _ in meshes] == list(solids)
    np.testing.assert_allclose(meshes[4][1].mean(axis=0)-meshes[0][1].mean(axis=0),
                               [.05, .02, 0.], atol=1e-12)
    assert all(f.min() >= 0 and f.max() < len(p) for _, p, f in meshes)
    # A conical bore can exceed the requested face deflection even when meshing succeeds.
    bore = Moved(Frustum(.00065, .00035, .00075), Placement(translation_m=(0., 0., -.000125)))
    shell = Body("cone", Boolean("difference", Cylinder(.002, .0005), (bore,)))
    section = Layout("inlet", (Instance("A", electrodes=(Electrode(shell, "V"),)),))
    (key, vertices, cells), = surface_meshes(placed_solids(section.electrode_geometry),
                                             deflection_m=1e-6, angle_rad=.35)
    centers = vertices[cells].mean(axis=1)
    radii = np.linalg.norm(centers[:,:2], axis=1)
    inside = (radii < .001) & (centers[:,2] > 1e-10) & (centers[:,2] < .0005-1e-10)
    assert key == ("A", "cone") and inside.any()
    np.testing.assert_allclose(radii[inside], .0006-.4*centers[inside,2], atol=1e-6, rtol=0)
    path = export_step(layout, tmp_path/"delivery", mode="parts")
    assert len(cold_read(path, layout)) == 8
    meta = path/"geometry.json"
    original = meta.read_text()
    members = json.loads(original)["members"]
    assert len(list(path.rglob("*.step"))) == 9
    assert len({(m["instance"], m["group"]) for m in members}) == 4
    row = members[4]
    mixed, _ = projection(layout, placed_steps={(row["instance"],row["body"]):path/row["file"]})
    assert mixed["b4.shape"] == "Import" and mixed["b4.x"] == mixed["b4.y"] == 0.
    assert mixed["b5.shape"] == "Cylinder" and mixed["b5.x"] != 0.
    with pytest.raises(FileExistsError):
        export_step(layout, path, mode="parts")
    meta.write_text(original.replace('"group": "even"', '"group": "odd"'))
    with pytest.raises(ValueError, match="(?i)index"):
        cold_read(path, layout)
    meta.write_text(original)
    (path/members[0]["file"]).write_bytes((path/members[4]["file"]).read_bytes())
    with pytest.raises(ValueError, match="STEP"):
        cold_read(path, layout)
    single = export_step(one.electrode_geometry, tmp_path/"one.step")
    assert len(cold_read(single, one.electrode_geometry)) == 4
    from msdesign.adapters.simion.geometry import native_gem, stl_gem
    thinner = replace(two, electrodes=replace(rods, sizing=replace(rods.profile, radius_m=.003)).electrodes).electrode_geometry
    params, _ = projection(thinner)
    assert params["b0.rx"] == .003 and params["b0.x"] == pytest.approx(.057)
    gem = native_gem(thinner, surface="none", pitch_m=.00025, extent_m=(.07, .04, .011)).gem
    assert "cylinder3d(57,20,1,57,20,9,3)" in gem
    new_path = export_step(thinner, tmp_path/"thin.step")
    rod = cold_read(new_path, thinner)["second", "rod_0"]
    assert rod.Volume() == pytest.approx(pi*3**2*8)
    assert rods.profile.radius_m == .0045

    folder = export_stl(two.electrode_geometry, tmp_path/"stl", deflection_m=1e-5, angle_rad=.1)
    meshes = json.loads((folder/"geometry.json").read_text())
    assert meshes["unit"] == "mm" and len(meshes["members"]) == 4
    assert not list(folder.glob("*.step"))
    for row in meshes["members"]:
        part = folder/row["file"]
        count, = np.fromfile(part, offset=80, count=1, dtype="<u4")
        # Binary STL stores one normal, three vertices and two attribute bytes per triangle.
        faces = np.fromfile(part, offset=84, dtype=[("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
        assert count == len(faces) > 0
        xyz = faces["v"].reshape(-1, 3)
        placed = next(e.body for _, e in two.electrode_geometry.members if e.body.name == row["body"])
        low, high = placed.bounds_m
        np.testing.assert_allclose([xyz.min(axis=0), xyz.max(axis=0)], np.multiply([low, high], 1000),
                                   atol=.011, rtol=0.)
    from msdesign.adapters.cadquery import verify_stl
    from msdesign.store.assets import fingerprint
    options = dict(identify=fingerprint, pitch_m=.00025, extent_m=(.08,.04,.012), origin_m=(0.,0.,0.),
                   surface="fractional", deflection_m=1e-5, angle_rad=.1, ideal_grids=())
    placed = stl_gem(two.electrode_geometry, folder, **options)
    assert placed.gem.count('stl("') == 4 and len(placed.groups) == 2
    placed.require_field_support()
    selection = ElectrodeSet("double", two.electrode_geometry.members)
    subset = export_stl(selection, tmp_path/"subset", deflection_m=1e-5, angle_rad=.1)
    with pytest.raises(ValueError, match="(?i)STL set"):
        stl_gem(layout, subset, **options)
    mixed = stl_gem(layout, subset, mesh_keys=selection.groups.keys(), **(options | dict(
        origin_m=(-.02,-.02,0.), extent_m=(.10,.06,.012))))
    assert mixed.gem.count("cylinder3d(") == mixed.gem.count('stl("') == 4
    assert len(mixed.groups) == 4
    with pytest.raises(ValueError, match="(?i)placement"):
        stl_gem(thinner, folder, **options)
    with pytest.raises(ValueError, match="(?i)accuracy"):
        stl_gem(two.electrode_geometry, folder, **(options | dict(deflection_m=1e-6)))
    part.write_bytes(part.read_bytes()[:-1])
    with pytest.raises(ValueError, match="(?i)length"):
        verify_stl(part, expected_bounds_m=row["bounds_m"], deflection_m=1e-5)
    with pytest.raises(ValueError, match="changed"):
        placed.require_field_support()


def test_direct_geometry_and_field_have_no_dependency_on_instrument_packages(tmp_path):
    import subprocess
    import sys
    program = """
import sys
for package in ('msdesign.components', 'msdesign.assemblies', 'msdesign.execution',
                'msdesign.compute', 'msdesign.store', 'msdesign.tracing', 'msdesign.particles',
                'msdesign.measurement', 'msdesign.analysis', 'research', 'cadquery', 'msdesign.adapters.cadquery'):
    sys.modules[package] = None
from msdesign.geometry.intersections import polynomial_crossings
from msdesign.geometry.shapes import ObservationPlane
import numpy as np
def path(u):
    z = np.zeros_like(u)
    return np.stack([z, z, u*(u-.5)*(u-1)], axis=-1), np.stack([z, z, 3*u*u-3*u+.5], axis=-1)
hits = list(polynomial_crossings([ObservationPlane.axial("middle", 0.)], path, 0., 1., degree=3))
np.testing.assert_allclose([h[0] for h in hits], [.5, 1.])
assert [bool(h[-1]) for h in hits] == [False, True]
assert "msdesign.geometry.material" not in sys.modules
from msdesign.fields.drive import PulseDrive, StaticDrive
from msdesign.fields.wiring import DriveTable
from msdesign.fields.response import GridDomain, ResponseBasis
from msdesign.fields.multipole import MultipoleField
from msdesign.geometry.curves import Polynomial
edge = Polynomial((.0005, 0., 125.), -.002, .002).as_bspline()
assert np.allclose(edge.position_m(np.linspace(-.002, .002, 9)),
                   edge.position_m(np.linspace(-.002, .002, 81))[::10])
from msdesign.geometry.electrodes import ElectrodeSet, Body, Electrode
from msdesign.geometry.placement import Placement
from msdesign.geometry.solids import Cylinder
from msdesign.adapters.comsol.geometry import projection
from msdesign.adapters.simion.geometry import native_gem
from msdesign.adapters.simion.grid import project_grid
from math import cos, sin, pi
for count in (4, 6, 12):
    order = count//2
    ideal = MultipoleField(order, .01, 0., .01, StaticDrive(10.))
    assert ideal.potential_v([.005,0.,0.], 0.) == 10*.5**order
    assert ideal.sample([.005,0.,0.], 0.).electric_v_m[0] == -1000*order*.5**(order-1)
    shape = Cylinder(.001, .01)
    electrodes = []
    for i in range(count):
        theta = 2*pi*i/count
        pose = Placement([[.8,0,.6],[0,1,0],[-.6,0,.8]],
                         [.02+.01*cos(theta), .02+.01*sin(theta), .003])
        electrodes.append(Electrode(Body("fresh_"+str(i),shape,pose),str(i%2)))
    geometry = ElectrodeSet.local("experiment",electrodes)
    params,_ = projection(geometry)
    projected = native_gem(geometry, surface="none",pitch_m=.0005,extent_m=(.05,.05,.02))
    gem, groups = projected.gem, projected.groups
    a, b = ("experiment", "0"), ("experiment", "1")
    table = DriveTable({b: StaticDrive(1), a: PulseDrive(4., 1., 2.)})
    raster = project_grid(geometry, drives=table, ideal_grids=())
    from msdesign.adapters.simion.geometry import numbered_voltages
    assert numbered_voltages(groups, raster.drives.voltages_v(1.)) == {groups[a]: 4., groups[b]: 1.}
    unit = np.ones((2,2,2,3))
    domain = GridDomain("free", ([0.,1.],)*3, unit*0, {a:unit, b:-unit})
    sample = ResponseBasis((domain,)).driven_by(table).sample((.5,.5,.5),1.)
    assert np.allclose(sample.electric_v_m, 3.)
    assert params["bodies"] == gem.count("cylinder3d(") == len(raster.node_counts) == count
    assert len(groups) == 2 and groups == raster.groups
    assert "cylinder3d(30,20,3,36,20,11,1)" in gem
    assert abs(params["b0.angle"]-36.86989764584402)<1e-10
"""
    subprocess.run([sys.executable, "-c", program], cwd=tmp_path, check=True)


def test_required_passages_depend_on_geometry_and_request_not_the_name():
    ring = bored(Cylinder(.004, .002), Cylinder(.002, .002))
    plug = Cylinder(.001, .002)
    for name in ("shield_wall", "arbitrary"):
        geometry = ElectrodeSet.local("a", [Electrode(Body(name, ring), "a"), Electrode(Body("plug", plug), "b")])
        assert project_grid(geometry).open_bores["a", name] == 0
        with pytest.raises(ValueError, match="blocked"):
            project_grid(geometry, required_bores=(("a", name),))

    # A flush port must not acquire a layer of grid nodes across its opening.
    slot = Moved(Box(.001, .002, .002), Placement(translation_m=(.0035, 0., 0.)))
    wall = Body("wall", Boolean("difference", Box(.008, .008, .002), (slot,)))
    grid = project_grid(ElectrodeSet.local("device", [Electrode(wall, "g")]))
    for point, expected in (((.004, 0., .001), 0), ((.004, .002, .001), 1)):
        index = np.rint((np.subtract(point, grid.origin_m))/grid.pitch_m).astype(int)
        assert grid.nodes[tuple(index)] == expected

    # An offset through-slot has two open ends but its interior side walls are metal.
    from msdesign.adapters.simion.geometry import native_gem
    from msdesign.geometry.solids import through_cut

    def cut(x, h):
        tool = Moved(Box(.001, .002, h), Placement(translation_m=(x, 0., 0.)))
        body = replace(wall, shape=replace(wall.shape, tools=(tool,)))
        geom = ElectrodeSet.local("device", [Electrode(body, "g")])
        gem = native_gem(geom, pitch_m=.0005, origin_m=(-.006,-.006,-.002),
                         extent_m=(.012,.012,.006), surface="fractional", ideal_grids=())
        return body, project_grid(geom), gem.gem
    body, nodes, text = cut(.001, .002)
    assert nodes.open_bores["device", "wall"] == 5
    assert "notin_inside {" in text and not body.contains((.001, .001, .001))
    for z in (0., .001, .002):
        for y, label in ((0., 0), (.001, 1)):
            index = np.rint((np.array([.001,y,z])-nodes.origin_m)/nodes.pitch_m).astype(int)
            assert nodes.nodes[tuple(index)] == label
    assert "notin_inside_or_on" in cut(.0035, .002)[2]  # Flush side port.
    assert "notin_inside_or_on" in cut(.001, .001)[2]  # Blind recess.
    # A 50 um through-slot lies between two coarse rows after installation.
    tool = Moved(Box(.001, .00005, .003), Placement(translation_m=(.00037, 0., -.0005)))
    shifted = replace(wall, shape=replace(wall.shape, tools=(tool,)),
                      placement=Placement(translation_m=(0., .00005, 0.)))
    geometry = ElectrodeSet.local("device", [Electrode(shifted, "g")])
    with pytest.raises(ValueError, match="through-bore axis"):
        project_grid(geometry, pitch_m=.0001)
    assert project_grid(geometry, pitch_m=.00005).open_bores["device", "wall"] == 41
    # Two touching cutters must not leave a sheet of metal on their shared face.
    pair = tuple(Moved(Box(.001, .002, .002), Placement(translation_m=(x, 0., 0.))) for x in (-.0005,.0005))
    split = replace(wall.shape, tools=pair)
    assert all(through_cut(split, tool) is None for tool in pair)
    # The short leg of an L may be flush at x=0 even though the stock extends past it.
    stock = Extrude(Path.polygon((-.004,-.004),(.003,-.004),(.003,-.002),(0.,-.002),(0.,.004),(-.004,.004)), .002)
    assert through_cut(Boolean("difference", stock, (pair[0],)), pair[0]) is None
    inset = Moved(Box(.001, .001, .002), Placement(translation_m=(-.0005, -.003, 0.)))
    assert through_cut(Boolean("difference", stock, (inset,)), inset) is not None


def test_composed_shapes_and_exact_step_source(tmp_path):
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import export_step, cold_read
    edge = Polynomial((.0005, 0., 125.), -.002, .002)
    loop = Path((edge, Line((.002,.001),(.002,0)), Line((.002,0),(-.002,0)), Line((-.002,0),(-.002,.001))))
    arc = Arc((0., 0.), .001, 0., pi)
    half = Extrude(Path((arc, Line((-.001, 0.), (.001, 0.)))), .002)
    cone = Frustum(.003, .002, .006)
    oval = EllipticCylinder(.001, .002, .005)
    # Trim an off-axis elliptic rod to a cone instead of giving it a flat approximation.
    shifted = Moved(oval, Placement(translation_m=(.002, 0., 0.)))
    cut = Boolean("intersection", cone, (shifted,))
    joined = Boolean("union", Cylinder(.002,.003), (Moved(Box(.004,.002,.002), Placement(translation_m=(0.,0.,.002))),))
    shapes = (cone, oval, cut, joined, half, Extrude(loop,.002))
    bodies = tuple(Body(str(i), s, Placement(translation_m=(i*.012,0.,0.))) for i,s in enumerate(shapes))
    geometry = ElectrodeSet.local("fixture", [Electrode(b,"a") for b in bodies])
    assert bodies[2].contains((.0267,0.,.001)) and not bodies[2].contains((.0267,0.,.004))
    assert bodies[3].contains((.036,0.,.0035))
    params, exterior = projection(geometry)
    assert params["b2.shape"] == "Intersection" and params["b2.1.x"] == .002
    assert params["b3.shape"] == "Union" and params["b3.1.z"] == .002
    assert params["b4.segments"] == 3 and params["b5.shape"] == "Extrude"
    assert exterior is None  # The uncut envelope cannot verify the trimmed geometry.
    with pytest.raises(ValueError, match="deflection_m"):
        project_grid(geometry)
    from msdesign.adapters.simion.geometry import native_gem
    options = dict(origin_m=(-.01,-.01,-.01), extent_m=(.08,.02,.02),
                   pitch_m=.00025, surface="fractional", ideal_grids=())
    with pytest.raises(ValueError, match="deflection_m"):
        native_gem(geometry, **options)
    gem = native_gem(geometry, deflection_m=1e-6, **options).gem
    assert "revolve_zx()" in gem and "cylinder(0,0,5,1,2,5)" in gem and "extrude_xy(" in gem
    path = export_step(geometry, tmp_path/"assembly", mode="package")
    parts = cold_read(path, geometry, atol_m3=1e-16)
    assert 0 < parts["fixture", "2"].Volume() < parts["fixture", "1"].Volume()
    for name, mm3 in (("0", 38*pi), ("1", 10*pi), ("4", pi), ("5", 16/3)):
        assert parts["fixture", name].Volume() == pytest.approx(mm3)
    label = json.loads((path/"geometry.json").read_text())["members"][5]["step_path"]
    exact = ExactSolid("ref", "v1", label)
    copy = ElectrodeSet.local("imported", [Electrode(Body("spline", exact), "b")])
    src = {("ref", "v1"): path/"assembly.step"}
    with pytest.raises(ValueError, match="(?i)source"):
        export_step(copy, tmp_path/"out.step", sources={("ref","v2"): path/"assembly.step"})
    out = export_step(copy, tmp_path/"out.step", sources=src)
    solid = cold_read(out, copy, sources=src)["imported","spline"]
    assert solid.Volume() == pytest.approx(16/3)
    assert solid.BoundingBox().xmin == pytest.approx(58., abs=1e-5)
    from msdesign.adapters.cadquery import bounds_m, contains, section, face_at, measure_solid
    from msdesign.adapters.comsol.geometry import geometry_batch
    cone = parts["fixture","0"]
    assert measure_solid(cone).straight_generators
    assert contains(cone, (0,0,.003)) and not contains(cone, (0,0,0))
    assert contains(cone, [(0,0,0), (0,0,.003), (.1,0,.003)]).tolist() == [False, True, False]
    disk, = section(cone, (0,0,.003), (0,0,1))
    assert disk.Area() == pytest.approx(pi*2.5**2)
    assert face_at(cone, (0,0,0)).Area() == pytest.approx(pi*3**2)
    with pytest.raises(ValueError):
        face_at(cone, (.003,0,0))
    source = {("ref","v1",label):out}
    with pytest.raises(ValueError, match="(?i)bounds"):
        projection(copy, sources=source)
    measured = {("imported","spline"):(bounds_m(solid), solid.Volume()*1e-9)}
    imported = projection(copy, sources=source, measurements=measured)
    assert imported[0]["b0.shape"] == "Import" and imported[1][0] == pytest.approx(.058)
    from msdesign.adapters.comsol.geometry import verify_geometry
    definition, box = imported
    inflated = list(box)
    inflated[0] -= 2.5e-6
    item = dict(name=definition["b0.name"], group=definition["b0.group"], domain=1, group_domains=[1],
                volume_m3=definition["b0.volume"], boundaries=[1, 2], kernel_bounds_m=inflated, sample_bounds_m=box)
    result = tmp_path/"geometry.json"
    report = dict(length_unit="m", domains=1, kernel_bounds_m=inflated, features={"body0": item},
                  definition=definition["definition"])
    result.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="(?i)bounds"):
        verify_geometry(result, imported)
    sampled = projection(copy, sources=source, measurements=measured, sample_atol_m={("imported","spline"):1e-7})
    checked = verify_geometry(result, sampled)
    assert not checked["bounds_checked"] and checked["bounds_m"] is None
    assert checked["sample_bounds_m"][item["name"]] == box
    item["sample_bounds_m"] = [box[0]+9.88e-7, *box[1:]]
    result.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="(?i)bounds"):
        verify_geometry(result, sampled)
    out.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="(?i)changed"):
        geometry_batch(None, None, tmp_path, imported)


def test_enclosing_boxes_preserve_late_contacts_and_closest_pair():
    cq = pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import geometry_relations

    solids = {(i, "part"): cq.Solid.makeBox(1, 1, 1, (x, 0, 0))
              for i, x in enumerate((0, 5, 30, 2, 2.5, 3.5))}
    _, b, _, d, e, f = solids
    overlaps, contacts, gap = geometry_relations(solids)
    assert overlaps == {(d, e): pytest.approx(.5e-9, abs=1e-16)}
    assert contacts == [(e, f)]
    assert gap == (pytest.approx(.0005), (b, f))


def test_step_edge_extrema_resolve_padding_without_trusting_rendering(tmp_path):
    cq = pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import measure_solid
    from msdesign.adapters.comsol.geometry import verify_geometry

    # A cylinder has straight generators. A sphere's extrema may lie inside its faces.
    assert not measure_solid(cq.Solid.makeSphere(5)).straight_generators
    solid = cq.Solid.makeCylinder(5, 1).cut(cq.Solid.makeCylinder(2, 1))
    step = tmp_path/"cap.step"
    solid.exportStep(str(step))
    part = ExactSolid("cap", "v1", "ring")
    g = ElectrodeSet.local("turn", [Electrode(Body("cap", part), "lens")])
    key = ("turn", "cap")
    kw = dict(sources={("cap","v1","ring"):step}, measurements={key:measure_solid(solid)})
    projected = projection(g, **kw)
    params, target = projected
    assert params["b0.edge_check"] == "on"
    with pytest.raises(ValueError, match="(?i)edge"):
        projection(g, **kw, sample_atol_m={key:1e-5})
    raw = (np.array(target) + np.tile([-2.5e-6, 2.5e-6], 3)).tolist()
    display = list(target)
    display[3] -= 9.88e-7
    edge = list(target)
    edge[3] -= 1e-10
    item = dict(name=params["b0.name"], group=params["b0.group"], domain=1, group_domains=[1],
                volume_m3=params["b0.volume"], boundaries=[1, 2], kernel_bounds_m=raw,
                edge_bounds_m=edge, sample_bounds_m=display)
    report = dict(length_unit="m", domains=1, kernel_bounds_m=raw, features={"body0": item},
                  definition=params["definition"])
    path = tmp_path/"geometry.json"

    def check():
        path.write_text(json.dumps(report))
        return verify_geometry(path, projected)

    result = check()
    assert result["bounds_checked"] and result["bounds_m"] == tuple(edge)
    assert result["kernel_bounds_m"] == tuple(raw) and not result["sample_bounds_m"]
    # A rotated object's local box can exceed the assembled shape's true extent.
    report["kernel_bounds_m"] = list(target)
    assert check()["bounds_m"] == tuple(edge)
    report["kernel_bounds_m"][3] -= 2e-8
    with pytest.raises(ValueError, match="Assembly kernel bounds exclude"):
        check()
    report["kernel_bounds_m"] = list(target)
    report["bounds_m"] = report.pop("kernel_bounds_m")
    with pytest.raises(ValueError, match="(?i)kernel bounds marker"):
        check()
    report["kernel_bounds_m"] = report.pop("bounds_m")
    # Even a plausible render cannot excuse a real overrun, missing edges or a clipped box.
    item["sample_bounds_m"] = target
    item["edge_bounds_m"] = raw
    with pytest.raises(ValueError, match="(?i)bounds"):
        check()
    del item["edge_bounds_m"]
    with pytest.raises(ValueError, match="(?i)bounds"):
        check()
    item["edge_bounds_m"] = edge
    raw[3] = display[3]
    with pytest.raises(ValueError, match="(?i)exclude reference solid"):
        check()


def test_native_round_solid_dimensions_are_independent_of_render_tessellation(tmp_path):
    from msdesign.adapters.comsol.geometry import verify_geometry

    rod = Electrode(Body("rod", Cylinder(.0002, .008)), "drive")
    projected = projection(ElectrodeSet.local("guide", [rod]))
    params, box = projected
    ratio = np.sinc(2/36)  # volume of an inscribed 36-sided prism relative to a cylinder
    item = dict(name=params["b0.name"], group=params["b0.group"], domain=1, group_domains=[1],
                volume_m3=params["b0.volume"]*ratio, boundaries=[1, 2, 3], kernel_bounds_m=box,
                edge_bounds_m=box, primitive="Cylinder", dimensions_m=[.0002, .0002, .008])
    path = tmp_path/"geometry.json"

    def check():
        path.write_text(json.dumps(dict(length_unit="m", domains=1, kernel_bounds_m=box,
                                        features={"body0": item}, definition=params["definition"])))
        return verify_geometry(path, projected)

    assert check()["relative_render_volume_errors"][item["name"]] == pytest.approx(ratio-1)
    for dimensions in ([.00021, .00021, .008], [.0002, .0002, .00801], []):
        item["dimensions_m"] = dimensions
        with pytest.raises(ValueError, match="dimensions"):
            check()


def test_edge_volume_only_for_convex_intersections_with_straight_generators():
    from msdesign.adapters.comsol.geometry import _check_edge_volume
    from msdesign.geometry.solids import SolidMeasure

    a = .001
    tool = Moved(Box(.004, .004, .05), Placement(translation_m=(0., 0., .001)))
    clipped = Boolean("intersection", Cylinder(a, .052), (tool,))
    shape = Body("clipped", clipped)
    geo = ElectrodeSet.local("guide", [Electrode(shape, "drive")])
    expected = pi*a*a*.05
    ref = SolidMeasure(((-a, -a, .001), (a, a, .051)), expected, straight_generators=True)
    settings, _ = projection(geo, measurements={("guide", "clipped"): ref})
    t = np.linspace(0, 2*pi, settings["b0.edge_hull"]+1)
    edges = np.array([np.c_[a*np.cos(t), a*np.sin(t), np.full_like(t, z)] for z in (.001, .051)])
    _check_edge_volume({"edge_samples_m": edges}, expected)
    # A reduced cross section with the same six extrema must still fail.
    edges[:, :, :2] *= 1-.08*np.sin(2*t)[None, :, None]**2
    with pytest.raises(ValueError, match="volume"):
        _check_edge_volume({"edge_samples_m": edges}, expected)
    hole = Body("ring", bored(Cylinder(a, .05), Cylinder(a/2, .05)))
    settings, _ = projection(ElectrodeSet.local("guide", [Electrode(hole, "drive")]))
    assert "b0.edge_hull" not in settings


def test_knot_insertion_and_adaptive_subdivision_preserve_definition():
    edge = BSplineCurve(degree=3, knots=(0.,)*4+(.4,)+(1.,)*4,
                        control_points_m=[(0.,0.),(.001,.003),(.002,-.004),(.003,.001),(.004,0.)])
    spans = bezier_spans(edge)
    assert len(spans) == 2
    for span, mid in zip(spans, (.2,.7)):
        np.testing.assert_allclose(np.array([1,3,3,1])@span/8, edge.position_m(mid), atol=1e-17)
    monotone = bezier_spans(edge, split_extrema=True)
    controls = np.asarray(monotone)
    dense = edge.position_m(np.linspace(0.,1.,10001))
    np.testing.assert_allclose(controls.min(axis=(0,1)), dense.min(axis=0), atol=1e-10)
    np.testing.assert_allclose(controls.max(axis=(0,1)), dense.max(axis=0), atol=1e-10)
    path = Path((edge,))
    line = polyline_m(path, deflection_m=1e-6)
    assert len(line) > len(polyline_m(path, deflection_m=1e-4))
    np.testing.assert_array_equal(line[[0,-1]], edge.position_m([0.,1.]))
    with pytest.raises(ValueError, match="(?i)limit"):
        polyline_m(path, deflection_m=1e-6, max_segments=2)


def test_convex_half_spaces_and_nested_boolean_gem():
    from msdesign.adapters.simion.geometry import native_gem
    points = np.eye(3)*.006
    hull = ConvexPolyhedron([(0,0,0), *points])
    with pytest.raises(ValueError, match="(?i)hull vertices"):
        ConvexPolyhedron([*hull.vertices_m, (.001,.001,.001)])
    part = Body("tip", hull)
    assert part.contains((.001,.001,.001)) and not part.contains((.003,.003,.003))
    shell = bored(Cylinder(.005,.007), Cylinder(.001,.007))
    shape = Boolean("intersection", shell, (hull,))
    geo = ElectrodeSet.local("field", [Electrode(Body("cut", shape),"g")])
    gem = native_gem(geo, pitch_m=.00025, origin_m=(-.005,-.005,0.), extent_m=(.01,.01,.01),
                        surface="none", ideal_grids=()).gem
    assert "within_inside_or_on" in gem
    assert gem.count("half_space(") == 4 and "notin_inside { cylinder3d(5,5,-7,5,5,14,1)" in gem
    far = Moved(Box(.001,.001,.005), Placement(translation_m=(.008,.001,0.)))
    def intersect(tool):
        body = Body("clip", Boolean("intersection", shell, (tool,)))
        return native_gem(ElectrodeSet.local("field", [Electrode(body, "g")]),
                          pitch_m=.00025, origin_m=(-.005,-.005,0.), extent_m=(.01,.01,.01),
                          surface="fractional", ideal_grids=()).gem
    with pytest.raises(ValueError, match="no overlapping"):
        intersect(far)
    assert intersect(Boolean("union", hull, (far,))) == intersect(hull)
    pytest.importorskip("cadquery")
    from msdesign.adapters.cadquery import placed_solids
    item = ElectrodeSet.local("field", [Electrode(part, "g")])
    assert placed_solids(item)["field","tip"].Volume() == pytest.approx(36.)


def test_gem_split_oversize_wedge_does_not_add_an_empty_intersection():
    from msdesign.adapters.simion.geometry import native_gem
    from msdesign.geometry.sector import SectorWindow

    band = SectorWindow(.00475, .00525, .003, pi/2).solid(spherical=True)
    geo = ElectrodeSet.local("test", [Electrode(Body("shell", band), "g")])
    gem = native_gem(geo, pitch_m=.000125, origin_m=(-.006,-.006,-.0035),
                        extent_m=(.012,.012,.007), deflection_m=1e-6,
                        surface="fractional", ideal_grids=()).gem
    assert gem.count("revolve_zx()") == gem.count("extrude_xy(") == 1


@pytest.mark.parametrize("hand", [-1, 1])
def test_helical_tube_surface_uses_the_same_curve_and_hand(hand):
    h = Helix(.003, .002, 2, hand)
    turns = np.array([.1, .3, 1.99])
    p, normal, tangent = h.tube_surface(turns, [0., pi/4, -pi/2], .0002)
    np.testing.assert_allclose(p-h.position_m(turns), .0002*normal, atol=1e-18)
    numerical = (h.position_m(turns+1e-6)-h.position_m(turns-1e-6))/(2e-6)
    np.testing.assert_allclose(numerical/np.linalg.norm(numerical, axis=1)[:,None], tangent, atol=1e-9)
    np.testing.assert_allclose(np.sum(normal*tangent, axis=1), 0., atol=1e-14)
    with pytest.raises(ValueError):
        h.tube_surface(1., 0., .004)
