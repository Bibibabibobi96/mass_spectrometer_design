"""Round trips exercise public inputs, physical reconstruction and independent delivery."""
from dataclasses import replace
from math import pi
from zipfile import ZipFile

import pytest

from msdesign.assemblies.assembly import Alignment, Assembly, Mount, as_assembly, differences, geometry_only
from msdesign.assemblies.designs.coaxial_oa_tof.coaxial import coaxial_example
from msdesign.assemblies.designs.wehnelt_gun.design import example_gun
from msdesign.components.collector.collector import PlanarCollector
from msdesign.components.electrostatic_deflector.plates import ParallelPlates
from msdesign.components.electrostatic_deflector.sector import ElectricSector
from msdesign.components.electrostatic_lens.electrodes import Ring, RoundLens
from msdesign.components.electrostatic_prism.wedge import RightAnglePrism
from msdesign.components.ion_mirror.planar_gridless import PlanarGridlessMirror, Plate
from msdesign.components.ion_processor.geometry import ElectrodeChange, two_pressure_design
from msdesign.components.ionization_cell.crossed import CrossedCell
from msdesign.components.magnetic_deflector.sector import MagneticSector
from msdesign.components.multipole import AlongPath, Multipole, Round, Segment, Taper
from msdesign.components.part.part import Part
from msdesign.components.stripe_corrector.corrector import StripeCorrector
from msdesign.components.stripe_corrector.profile import NormalizedProfile, StripeProfile
from msdesign.fields.accuracy import FieldAccuracy, Resolution
from msdesign.fields.drive import RFDrive, SampledDrive, StaticDrive
from msdesign.fields.timing import Action, Control, Trigger
from msdesign.fields.wiring import PhaseLock
from msdesign.geometry.curves import BSplineCurve
from msdesign.geometry.electrodes import Body, definition_signature
from msdesign.geometry.placement import Placement, align
from msdesign.geometry.sector import SectorWindow
from msdesign.geometry.solids import Cylinder
from msdesign.geometry.stack import AffineLength
from msdesign.model_io import (
    Adjustment, Contents, inspect_model, open_model, open_package,
    open_reference, package_bytes, pin, save_model, save_package,
)
from msdesign.physics.parameters import parameters, updated_inputs
from msdesign.store.codecs.parameters import read_parameters, write_parameters


def test_follow_or_freeze_selected_physical_features_and_gaps(tmp_path):
    from msdesign.assemblies.measurements import Leg, Location, locations, site_changes, sites
    from msdesign.geometry.measurement import Section

    spans = tuple(Segment(f"s{i+1}", .0016*i, .0016*i+.0012) for i in range(4))
    pole = Multipole(4, .001, Round(.00035), spans)
    part = sites(pole)
    assert part["center"].frame.translation_m[2] == pytest.approx(.003)
    assert part["gap", "s2", "s3"].frame.translation_m[2] == pytest.approx(.003)
    assert len(locations(pole, group="segment")) == 4
    lens = RoundLens((Ring.tube("A", "A", bore_m=.001, outer_m=.003, start_m=0., stop_m=.002),))
    unit = Assembly((Mount("rod", pole), Mount("lens", lens, Alignment("rod", "exit", "entrance", .001))))
    pair = Assembly((Mount("a", unit), Mount("b", unit, Placement(translation_m=(0., .01, 0.)))))
    end = locations(pair, "a/rod")["exit"]
    gap = Leg(end, Location("a/lens", RoundLens, "entrance"))
    frozen = gap.sections([.5], design=pair)[0]
    assert frozen.frame.translation_m[2] == pytest.approx(.0065)
    pick = Location("b/rod", Multipole, ("segment", "s4"), radius_fraction=.75)
    record = Contents({"design": pair, "locations": (pick, frozen), "gap": gap,
                       "metrics": (*dict(pole.suggested_metrics)["guiding"], "custom_loss")})
    path = tmp_path / "probes.zip"
    save_package(path, record)
    opened, missing = open_package(path)
    assert not missing and opened.items["gap"] == gap
    save_model(tmp_path / "selection.json", opened.select("locations", "metrics"))
    dynamic, absolute = open_model(tmp_path / "selection.json").items["locations"]
    assert absolute == frozen and type(absolute) is Section and dynamic.resolve(pair).radius_m == .00075
    renamed = pair.renamed("b", "right")
    with pytest.raises(KeyError):
        dynamic.resolve(renamed)
    assert dynamic.renamed("b", "right").resolve(renamed) == dynamic.resolve(pair)
    shortened = replace(pole, segments=spans[:3])
    with pytest.raises(KeyError):
        replace(pick, instance="part").resolve(shortened)
    with pytest.raises(ValueError):
        replace(end, instance="part").resolve(lens)
    added, removed, changed = site_changes(part, sites(shortened))
    assert not added and ("segment", "s4") in removed and "exit" in changed
    staggered = replace(pole, segments=(replace(spans[0], sites=(0, 2)), spans[1]))
    assert not locations(staggered, group="gap")


def test_design_path_keeps_bend_basis_and_does_not_infer_flight(tmp_path):
    from msdesign.assemblies.measurements import Leg, Location, locations
    from msdesign.analysis.fields.quality import directional_field_v_m
    from msdesign.analysis.fields.harmonics import Ring as ProbeRing, ring_spectra
    from msdesign.fields.multipole import MultipoleField
    from msdesign.fields.query import measure

    guide = Multipole(2, .001, Round(.0005), (Segment("a", 0., .006),))
    axis = Leg(Location("part", Multipole, 0.), Location("part", Multipole, 1.), follow=True)
    for angle in (pi/2, pi):
        bend = guide.with_bend(.006, angle)
        a, b, c = axis.sections([0., .5, 1.], design=bend)
        assert a.frame.rotation[0, 0] == pytest.approx(1.)
        assert b.frame.rotation[1, 0] > .7
        assert c.frame.rotation[0, 0] == pytest.approx(-1. if angle == pi else 0.)
    arc = next(iter(locations(bend, group="span").values()))
    with pytest.raises(KeyError):
        arc.resolve(guide.with_bend(.006, pi, inlet_m=.003))
    local = Leg(axis.start, curve=bend.route.line, initial_x=(1., 0., 0.))
    save_model(tmp_path/"local.json", Contents({"route": (local, axis, local)}))
    reopened = open_model(tmp_path/"local.json").items["route"]
    assert reopened == (local, axis, local)
    assert reopened[0].sections([.5], design=guide)[0].frame == b.frame
    taper = replace(guide, route=Taper(.0008))
    sections = axis.sections([.25, .75], design=taper)
    assert sections[0].radius_m > sections[1].radius_m
    rings = [ProbeRing.at(x, count=32, radius_m=r) for x in sections for r in (.0004, .75*x.radius_m)]
    model = MultipoleField(2, .001, 0., .006, StaticDrive(10.), exit_radius_m=.0008)
    data = measure(model, [r.positions_m for r in rings], 0., quantity="potential_v", condition="taper")
    rows = ring_spectra(rings, data, max_order=10)
    clocks = data.values*0.
    same = ring_spectra(rings, replace(data, time_s=clocks), max_order=10)
    assert same[0].cosine_v.tolist() == rows[0].cosine_v.tolist()
    clocks[-1, -1] = 1e-15
    with pytest.raises(ValueError, match="common time"):
        ring_spectra(rings, replace(data, time_s=clocks), max_order=10)
    assert rows[0].cosine_v[1] < rows[2].cosine_v[1]
    assert rows[1].cosine_v[1] == pytest.approx(rows[3].cosine_v[1])
    def at(i):
        return measure(model, rings[i].positions_m, 0., quantity="potential_v", condition="taper")
    slope = directional_field_v_m(at(0), at(2), [0, 0, 1])
    assert slope[0] == pytest.approx((rows[0].cosine_v[1]-rows[2].cosine_v[1])/.003)
    with pytest.raises(ValueError, match="fixed transverse"):
        directional_field_v_m(at(1), at(3), [0, 0, 1])
    with pytest.raises(ValueError):
        ring_spectra(rings[::-1], data, max_order=10)


def test_independent_inputs_fixed_stack_and_normalized_curve(tmp_path):
    p = Plate(.06, .2, .002, (AffineLength(), .18))
    stack = PlanarGridlessMirror((("entrance", p), ("exit", p)), (None,), length_m=.01,
                                 anchor="exit", face="back", common_width_m=.02)
    path = tmp_path / "mirror.msd.json"
    save_model(path, stack)
    x = open_model(path)
    assert x == stack and x.plates[0][1] is x.plates[1][1]
    assert x.positions[0] == pytest.approx((-.01, -.002))
    changed = x.with_plate("entrance", thickness_m=.004)
    assert changed.positions[1] == pytest.approx((.004,))
    assert x.positions[1] == pytest.approx((.006,))
    assert changed.plates[1][1].thickness_m == .002
    with pytest.raises(ValueError, match="negative gap"):
        x.with_plate("exit", thickness_m=.009)
    with pytest.raises(ValueError, match="clearance"):
        replace(x, common_width_m=.06)
    assert "positions" not in {k for k, _, _ in parameters(x)}
    assert next(m for k, _, m in parameters(p) if k == "slot_m")["unit"] == "m"
    with pytest.raises(ValueError, match="Missing"):
        x.wiring("mirror")
    line = BSplineCurve(degree=1, knots=(0., 0., 1., 1.), control_points_m=((0., 0.), (1., .3)))
    curve = NormalizedProfile(StripeProfile.flat_top(line, 1.), .2, .05)
    stripe = StripeCorrector(curve, .004, .01, .002, .005, .001, .006)
    save_model(path, stripe)
    y = open_model(path)
    assert y.outline == stripe.outline and y.electrodes == stripe.electrodes
    assert replace(y.profile, length_m=.4).resolve().width_m(.2) == pytest.approx(.0425)


def test_processor_edits_and_open_oa_have_independent_saved_inputs(tmp_path):
    from msdesign.components.orthogonal_accelerator import ShieldedAccelerator
    from msdesign.model_io.model import document, restore

    processor = replace(two_pressure_design(), changes=(
        ElectrodeChange("pull", .0001, Placement(translation_m=(0., .00002, 0.))),
        ElectrodeChange("inner_plus", shape=Cylinder(.0001, .0002))))
    oa = ShieldedAccelerator(edges_m=(0., .005, .01), plate_size_m=(.014, .01), aperture_size_m=(.008,))
    path = tmp_path / "inputs.json"
    save_model(path, Contents({"ip": processor, "oa": oa}))
    parts = open_model(path).items
    assert parts["ip"].electrodes == processor.electrodes
    assert parts["oa"].ideal_grids == oa.ideal_grids
    assert parts["oa"].bodies == oa.bodies
    old = document(processor)
    assert parts["ip"].bodies == processor.bodies
    with pytest.raises(ValueError, match="Inactive inputs"):
        updated_inputs(parts["ip"], {"changes": {1: {"edge_sag_m": 0.}}})
    for version in (1, 2, 3):
        old["definitions"]["model"]["version"] = version
        with pytest.raises(ValueError, match="rectilinear_processor"):
            restore(old)


def test_mixed_designs_and_pure_geometry(tmp_path):
    window = SectorWindow(.09, .11, .03, pi/2)
    ring = Ring.tube("lens", "private", bore_m=.005, outer_m=.006, start_m=0., stop_m=.02)
    curve = AlongPath.circular(.01, pi)
    guide = Multipole(3, .001, Round(.0005), (Segment("", 0., curve.line.length_m),), route=curve)
    gun = example_gun()
    designs = (coaxial_example().design, gun.design,
               RoundLens((ring,)), ElectricSector(window, .001, "cylinder"), MagneticSector(window),
               ParallelPlates(.005, .01, .02, .001), RightAnglePrism(.01, .002, .003),
               CrossedCell.square(.005, .01, .001, .002), two_pressure_design(), guide,
               Multipole(4, .004, Round(.001), (Segment("", 0., .05),), route=Taper(.002)),
               PlanarCollector(Cylinder(.005, .001)))
    device = Assembly(tuple(Mount(f"m{i}", part) for i, part in enumerate(designs)))
    path = tmp_path / "instrument.msd.json"
    save_model(path, device)
    twin = open_model(path)
    assert not list(differences(device, twin))
    assert twin.layout("instrument", electrodes=False, planes=True).instance("m8").planes == ()
    assert twin.extract("m9").section(.01)[0] == guide.section(.01)[0]
    assert twin.extract("m10").section(.05)[1] == pytest.approx(.002)
    assert twin.extract("m1/emitter").turns == 5
    assert twin.extract("m0/oa").bodies == device.extract("m0/oa").bodies
    save_model(path, geometry_only(device))
    geometry = open_model(path)
    assert "private" not in path.read_text() and "tungsten" not in path.read_text()
    assert geometry.solids("sample") == twin.solids("sample")
    with pytest.raises(ValueError, match="Missing"):
        geometry.wiring()
    assert geometry.extract("m0/oa").wiring("oa") == twin.extract("m0/oa").wiring("oa")
    for name in ("m0/detector", "m2", "m9", "m11"):
        with pytest.raises(ValueError, match="Missing"):
            geometry.extract(name).wiring(name)


def test_nested_datums_boundaries_and_partial_delivery(tmp_path):
    instrument = coaxial_example().design
    pair = Assembly((Mount("one", instrument),
                     Mount("two", instrument, Alignment("one", "mirror/entrance", "oa/repeller", .2))))
    assert pair.frame("two/oa", "repeller").translation_m[2] == pytest.approx(.32)
    assert len(pair.ideal_grids) == 2*len(instrument.ideal_grids)
    assert len(pair.required_bores) == 2*len(instrument.required_bores)
    assert len(pair.electrical("pair")[0].members) == 2*len(instrument.layout.electrode_geometry.members)
    bracket = Part((Body("fixture", Cylinder(.001, .01)),), mechanical=True)
    rear = Part((Body("left", Cylinder(.001, .001)),), group="bias")
    front = replace(rear, group="front", gains=(("dc", 1.), ("aux", -1.)))
    device = Assembly((Mount("rear", rear), Mount("front", front), Mount("support", bracket)),
                      shared=((("front", "aux"), ("rear", "bias")),))
    file = tmp_path / "source.msd.zip"
    save_package(file, Contents(dict(design=device, other=instrument)))
    directory = inspect_model(file)
    assert directory.items == {"design": ("assembly", 2), "other": ("coaxial_oa_tof", 1)}
    snapshot = directory.read(("design",))
    assert tuple(snapshot.items) == ("design",)
    assembly = as_assembly(snapshot.items["design"])
    assert len(assembly.solids("sample").members) == 3
    assert assembly.layout("sample", electrodes=False, planes=True).planes == ()
    bodies, wiring = assembly.electrical("sample")
    assert len(bodies.members) == 2
    table = wiring.bind({("rear","bias"): StaticDrive(12.), ("front","dc"): StaticDrive(3.)})
    assert table.voltages_v(0.)["front","front"] == -9.
    with pytest.raises(ValueError, match="Missing"):
        as_assembly(geometry_only(rear)).electrical("sample")


def test_repeat_shared_supply_and_controls(tmp_path):
    rod = Multipole(2, .004, Round(.001), (Segment("", 0., .05),))
    link = rod.with_aperture(.004, keep="ratio")
    rf, follower = ("one/q", "rf"), ("two/q", "rf")
    dc = ("one/q", "dc")
    pose = align(Placement(), Placement(translation_m=(.01, .02, .03)), roll_rad=.33)
    unit = Assembly((Mount("q", link, pose),))
    device = Assembly((Mount("one", unit), Mount("two", unit, pose), Mount("other", replace(rod))),
                      shared=((("two/q", "dc"), dc),), locks=(PhaseLock(rf, follower, pi),))
    wave = SampledDrive([0., .001], [1., 2.], 0., 0., None, "linear", "hold", 1)
    table = device.wiring().bind({rf: RFDrive(3., 1e6), follower: RFDrive(4., 1e6, pi), dc: wave,
                                  ("other", "dc"): StaticDrive(0.), ("other", "rf"): StaticDrive(0.)})
    control = Control(Trigger("causal", 0., .001), (Action(rf, .002, .003),))
    file = tmp_path / "shared.msd.json"
    save_model(file, Contents(dict(design=device, drives=table, control=control,
                                   accuracy=FieldAccuracy(Resolution.isotropic(1e-4)))))
    items = open_model(file).items
    recovered, drives = items["design"], items["drives"]
    assert recovered.extract("one") is recovered.extract("two")
    assert tuple(recovered.uses(recovered.extract("one/q"))) == ("one/q", "two/q")
    detached = recovered.detached("one")
    assert detached.extract("one/q") is not recovered.extract("two/q")
    assert detached.extract("two") is recovered.extract("two")
    assert detached.wiring() == recovered.wiring()
    projected = geometry_only(recovered)
    assert projected.extract("one").shared is None
    assert projected.extract("one/q") is projected.extract("two/q")
    assert projected.extract("one/q").connections is None
    with pytest.raises(TypeError):
        geometry_only(table)
    with pytest.raises(ValueError, match="immutable physical"):
        Mount("conditions", table)
    assert ("shared_design", "one") in set(differences(recovered, detached))
    assert recovered.extract("two/q", installed=True).placement == pose.compose(pose)
    assert recovered.wiring() == drives.wiring and items["control"] == control
    assert drives.voltages_v(.0001) == table.voltages_v(.0001)
    assert drives.selected(follower).channels.keys() == {follower}
    assert drives.for_instance("two").channels.keys() == {dc, follower}
    with pytest.raises(ValueError, match="phase"):
        drives.updated({rf: RFDrive(2., 2e6)})
    changed = updated_inputs(recovered.extract("one/q"), {"aperture_m": .008})
    assert updated_inputs(changed, {"segments": {0: {"stop_m": .06}}}).stop_m == .06
    with pytest.raises(ValueError, match="independent"):
        updated_inputs(changed, {"profile": Round(.002)})
    with pytest.raises(ValueError, match="index"):
        updated_inputs(changed, {"segments": {-1: changed.segments[0]}})
    with pytest.raises(ValueError, match="Invalid input"):
        updated_inputs(changed, {"order": True})
    meta = {k: info for k, _, info in parameters(wave)}
    assert meta["samples"]["unit"] == "V" and meta["interpolation"]["choices"] == ("linear", "hold")
    scaled = updated_inputs(wave, {"scale_v": 2.})
    assert next(m for k, _, m in parameters(scaled) if k == "samples")["unit"] == "1"
    assert changed.profile.radius_m == .002
    single = recovered.with_part("one/q", changed)
    assert single.extract("two/q") is recovered.extract("one/q")
    both = recovered.with_part("one/q", changed, shared=True)
    assert both.extract("one") is both.extract("two")
    assert both.extract("two/q") is changed and both.extract("other").profile.radius_m == .001
    assert definition_signature(link.electrodes) == definition_signature(rod.electrodes)
    assert definition_signature(changed.electrodes) != definition_signature(rod.electrodes)
    assert list(differences(link, rod)) == [("sizing",)]
    assert link != rod and link.fixed_section() == rod

    relative = Assembly((Mount("first", rod, pose),
                         Mount("next", link, Alignment("first", "exit", "entrance", gap_m=.01))))
    inside = Assembly((Mount("a", rod), Mount("b", rod)))
    twins = Assembly((Mount("left", inside), Mount("right", inside)))
    branch = twins.detached("left")
    assert branch.extract("left/a") is branch.extract("left/b") is not rod
    assert branch.extract("right/a") is rod
    assert branch.with_part("left/a", changed, shared=True).extract("right") is inside
    save_model(file, relative)
    relative = open_model(file)
    independent = relative.extract("next", installed=True)
    moved = relative.with_part("first", replace(rod, segments=(Segment("", 0., .08),)))
    assert moved.frame("next", "entrance").translation_m == pytest.approx(pose.position((0., 0., .09)))
    assert independent.placement.translation_m == pytest.approx(pose.position((0., 0., .06)))
    with pytest.raises(ValueError, match="earlier"):
        Assembly(relative.mounts[::-1])


def test_selection_pins_and_version_errors(tmp_path, monkeypatch):
    file = tmp_path / "design.msd.json"
    design = PlanarCollector(Cylinder(.005, .001))
    save_model(file, design)
    assert open_model(file) == design
    ref = pin(file, name="source.msd.json", revision="R1")
    assert open_reference(ref, file) == design
    batch = Contents(dict(design=design, external=ref, tuning=Adjustment(("ion", "dc"), -4., 4., "V")))
    archive = tmp_path / "delivery.msd.zip"
    with pytest.raises(ValueError, match="Unselected"):
        save_package(archive, batch.select("design"), files={ref.name: file})
    payload = batch.select("design", "external")
    planned = package_bytes(payload, files={ref.name: file})
    save_package(archive, payload, files={ref.name: file})
    assert archive.stat().st_size <= planned
    save_model(file, replace(design, grounded=False))
    with pytest.raises(ValueError, match="revision"):
        open_reference(ref, file)
    original, missing = open_package(archive, extract_to=tmp_path / "cold")
    assert not missing and "tuning" not in original.items
    assert open_reference(ref, tmp_path / "cold" / ref.name) == design
    with pytest.raises(ValueError, match="Unsafe"):
        save_package(tmp_path / "bad.zip", replace(ref, name="../x"), files={"../x": file})
    external = tmp_path / "external.msd.zip"
    save_package(external, batch)
    separate = tmp_path / "mixed.msd.json"
    save_model(separate, batch)
    mixed = read_parameters(separate)
    mixed["definitions"]["model"]["data"]["items"]["pairs"][2][1]["version"] = 3
    write_parameters(separate, mixed)
    assert open_model(separate, only=("design",)).items == {"design": design}
    with pytest.raises(ValueError, match="version"):
        open_model(separate)
    checked = []
    read = ZipFile.read

    def counted(self, name, *args, **kwargs):
        checked.append(name)
        return read(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "read", counted)
    assert open_package(external)[1] == (ref,)
    assert open_package(archive)[0].items["design"] == design
    directory = inspect_model(archive)
    assert directory.attachments == ("files/"+ref.name,) and directory.items["external"] == ("resource", 1)
    assert directory.read(("design",)).items == {"design": design}
    with pytest.raises(ValueError, match="repeated"):
        directory.read(("design", "design"))
    assert checked == ["model.msd.json"] * 3
    data = read_parameters(file)
    node = data["definitions"]["model"]
    node["version"] += 1
    write_parameters(file, data)
    assert inspect_model(file).definitions["model"] == ("planar_collector", 3)
    with pytest.raises(ValueError, match="version"):
        open_model(file)
    node["version"] -= 1
    node["data"]["plate"] = {"ref": "model"}
    write_parameters(file, data)
    with pytest.raises(ValueError, match="circular"):
        open_model(file)
    file.write_text('{"format": 1, "format": 2}')
    with pytest.raises(ValueError, match="Repeated"):
        open_model(file)
