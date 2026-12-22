"""Round trips exercise public inputs, physical reconstruction and independent delivery."""
from dataclasses import replace
from math import pi
from zipfile import ZipFile

import pytest

from msdesign.assemblies.assembly import Alignment, Assembly, Mount, as_assembly
from msdesign.assemblies.designs.coaxial_oa_tof.coaxial import coaxial_example
from msdesign.assemblies.designs.wehnelt_gun.design import TransverseGun, example_gun
from msdesign.components.collector.collector import PlanarCollector
from msdesign.components.electrostatic_deflector.plates import ParallelPlates
from msdesign.components.electrostatic_deflector.sector import ElectricSector
from msdesign.components.electrostatic_lens.electrodes import Ring, RoundLens
from msdesign.components.electrostatic_prism.wedge import RightAnglePrism
from msdesign.components.ion_mirror.planar_gridless import PlanarGridlessMirror, Plate
from msdesign.components.ion_processor.geometry import two_pressure_design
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
    Adjustment, Contents, differences, geometry_only, inspect_model, open_model, open_package,
    open_reference, parameters, pin, read_items, save_model, save_package,
)
from msdesign.store.codecs.parameters import read_parameters, write_parameters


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
    stripe = StripeCorrector(curve, .004, .01, (.002, .195))
    save_model(path, stripe)
    y = open_model(path)
    assert y.outline == stripe.outline and y.electrodes == stripe.electrodes
    assert replace(y.outline_yz, length_m=.4).resolve().width_m(.2) == pytest.approx(.0425)


def test_mixed_designs_and_pure_geometry(tmp_path):
    window = SectorWindow(.09, .11, .03, pi/2)
    ring = Ring.tube("lens", "private", bore_m=.005, outer_m=.006, start_m=0., stop_m=.02)
    curve = AlongPath.circular(.01, pi)
    guide = Multipole(3, .001, Round(.0005), (Segment("", 0., curve.line.length_m),), route=curve)
    gun = example_gun()
    designs = (coaxial_example().design, TransverseGun(gun.emitter, gun.optics, .0009),
               RoundLens((ring,)), ElectricSector(window, .001, "cylinder"), MagneticSector(window),
               ParallelPlates(.005, .01, .02, .001), RightAnglePrism(.01, .002, .003),
               CrossedCell(.005, .01, .001, .002), two_pressure_design(), guide,
               Multipole(4, .004, Round(.001), (Segment("", 0., .05),), route=Taper(.002)),
               PlanarCollector(Cylinder(.005, .001)))
    device = Assembly(tuple(Mount(f"m{i}", part) for i, part in enumerate(designs)))
    path = tmp_path / "instrument.msd.json"
    save_model(path, device)
    twin = open_model(path)
    assert not list(differences(device, twin))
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
    for name in ("m0/oa", "m0/detector", "m2", "m9", "m11"):
        with pytest.raises(ValueError, match="Missing"):
            geometry.extract(name).wiring(name)


def test_nested_datums_boundaries_and_partial_delivery(tmp_path):
    instrument = coaxial_example().design
    pair = Assembly((Mount("one", instrument),
                     Mount("two", instrument, Alignment("one", "mirror/entrance", "oa/repeller", .2))))
    assert pair.frame("two/oa", "repeller").translation_m[2] == pytest.approx(.32)
    assert len(pair.ideal_grids) == 2*len(instrument.ideal_grids)
    assert len(pair.required_bores) == 2*len(instrument.required_bores)
    assert len(pair.electrical("pair")[0].members) == 20
    bracket = Part((Body("fixture", Cylinder(.001, .01)),), mechanical=True)
    rear = Part((Body("left", Cylinder(.001, .001)),), group="bias")
    front = replace(rear, group="front", gains=(("dc", 1.), ("aux", -1.)))
    device = Assembly((Mount("rear", rear), Mount("front", front), Mount("support", bracket)),
                      shared=((("front", "aux"), ("rear", "bias")),))
    file = tmp_path / "source.msd.zip"
    save_package(file, Contents(dict(design=device, other=instrument)))
    names, read = read_items(file)
    assert names == {"design": "assembly", "other": "coaxial_oa_tof"}
    snapshot = read(("design",))
    assert tuple(snapshot.items) == ("design",)
    assembly = as_assembly(snapshot.items["design"])
    assert len(assembly.solids("sample").members) == 3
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
    detached = recovered.with_part("one", replace(recovered.extract("one")))
    assert ("shared_design", "one") in set(differences(recovered, detached))
    assert recovered.extract("two/q", installed=True).placement == pose.compose(pose)
    assert recovered.wiring() == drives.wiring and items["control"] == control
    assert drives.voltages_v(.0001) == table.voltages_v(.0001)
    assert drives.selected(follower).channels.keys() == {follower}
    assert drives.for_instance("two").channels.keys() == {dc, follower}
    with pytest.raises(ValueError, match="phase"):
        drives.updated({rf: RFDrive(2., 2e6)})
    changed = replace(recovered.extract("one/q"), aperture_m=.008)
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
    save_package(archive, batch.select("design", "external"), files={ref.name: file})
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
    assert checked == ["model.msd.json"] * 2
    data = read_parameters(file)
    node = data["definitions"]["model"]
    node["version"] = 2
    write_parameters(file, data)
    assert inspect_model(file)[1]["model"] == ("planar_collector", 2)
    with pytest.raises(ValueError, match="version"):
        open_model(file)
    node["version"] = 1
    node["data"]["plate"] = {"ref": "model"}
    write_parameters(file, data)
    with pytest.raises(ValueError, match="circular"):
        open_model(file)
    file.write_text('{"format": 1, "format": 2}')
    with pytest.raises(ValueError, match="Repeated"):
        open_model(file)
