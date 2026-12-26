"""Integration checks with real models and CAD. No commercial runtimes or study inputs."""
from dataclasses import replace
from math import pi

import numpy as np
import pytest

pytest.importorskip("msdesign_gui")
from msdesign.adapters.cadquery.solids import source_members
from msdesign.adapters.cadquery.step import cold_read, geometry_relations, placed_solids
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.fields.drive import StaticDrive, RFDrive, PulseDrive, Ramp, Sweep, SampledDrive, Segments
from msdesign.geometry.placement import Placement
from msdesign.geometry.solids import ExactSolid
from msdesign.model_io import Contents, inspect_model, save_package
from msdesign.model_io.model import document, restore

from msdesign_gui.document import Document
from msdesign_gui.examples import COMPONENTS, SHAPES, analyzer, crossed_source, lens, mounted, rods, shape_example, split, tandem
from msdesign_gui.export import deliver
from msdesign_gui.files import bind_step, verified_paths
from msdesign_gui.installation import change_mount


def test_free_installation_and_naming():
    for name in (*COMPONENTS, *SHAPES):
        d = Document(COMPONENTS[name]() if name in COMPONENTS else shape_example(name))
        clone = restore(document(d.design))
        assert type(clone) is type(d.design)
        if name != "Magnetic reference":
            assert d.assembly.solids("CAD").members
            d.electrical()
    d = Document(None).insert(Mount("first", rods())).insert(mounted(.04, "second", lens()))
    assert tuple(d.assembly.instances) == ("first", "second")
    turn = Placement(((0, 0, 1), (0, 1, 0), (-1, 0, 0)), (.01, .02, .02))
    assert Placement().separation(turn) == pytest.approx((.03, pi/2, None))
    nested = Assembly((Mount("a", d.design), Mount("b", d.design, turn)))
    repeated = Document(nested).replace_part("a/first", lens(), shared=True)
    assert repeated.design.extract("a") is repeated.design.extract("b")
    assert repeated.design.extract("b/first") is repeated.design.extract("a/first")
    assert nested.frame("b/first", "entrance") == turn
    view = nested.extract("b/second", installed=True)
    assert view.placement.translation_m == pytest.approx([.05, .02, .02])
    assert nested.with_part("b/first", lens()).extract("a") is d.design
    pair = tandem().renamed("front", "first")
    assert pair.table().voltages_v(.25e-6)["first", "even"] == pytest.approx(105.)
    assert pair.assembly.frame("rear", "entrance") == tandem().assembly.frame("rear", "entrance")
    record = document(pair.design)
    mount = record["definitions"]["model"]["data"]["mounts"][1]["data"]["placement"]
    del mount["data"]["opposed"]
    with pytest.raises(ValueError):
        restore(record)
    mount["version"] = 1
    assert restore(record).frame("rear", "entrance") == pair.assembly.frame("rear", "entrance")


def test_linked_openings_and_fixed_divider(tmp_path):
    d = analyzer()
    changed = d.edit_plate("positive", "b", slot_m=(.031, .09))
    assert changed.negative is d.optics.mirror
    assert dict(changed.optics.mirror.plates)["b"].slot_m[0] == .031
    linked = replace(changed, common_opening_m=.005).assembly
    for path in ("outer", "inner", "outer_opposite", "inner_opposite"):
        assert linked.extract(path).gap_m == .005
    mirror = replace(COMPONENTS["Gridded mirror"](), stages_m=(.01, .02, .03), ring_counts=(1, 2, 3), ring_keys=())
    d = Document(mirror, {("part", k): StaticDrive(100*i) for i, k in enumerate(mirror.endpoints)})
    assert len(d.assembly.ideal_grids) == 3
    assert d.table().voltages_v(0.)["part", "stage3_ring_1"] == 225.
    options = dict(extent_m=(.044, .044, .065), pitch_m=(.0005, .0005, .00025),
                   deflection_m=1e-5, window_s=(0., 4e-6))
    out = deliver(d, tmp_path/"mirror", "SIMION", origin_m=(-.022, -.022, -.002), **options)
    assert "225 V" in (out/"README.md").read_text()
    with pytest.raises(ValueError):
        deliver(d, tmp_path/"off_grid", "SIMION", origin_m=(-.022, -.022, -.00205), **options)


def test_opposed_guns_and_off_axis_extraction():
    d = crossed_source()
    a = d.assembly
    left = a.frame("left/optics", "anode_exit")
    right = a.frame("right/optics", "anode_exit")
    assert left.separation(right) == pytest.approx((.022, pi, .022))
    assert a.frame("lens", "entrance").translation_m == pytest.approx([.012, 0., 0.])
    assert a.extract("left") is a.extract("right")
    channels = d.table().voltages_v(0.)
    assert channels["left/optics", "anode"] == channels["right/optics", "anode"] == 70.
    assert len(d.electrical()[-1]) == 12
    detached = change_mount(None, d, "right", "Detach")
    assert detached.design.extract("left") is not detached.design.extract("right")
    assert detached.table().voltages_v(0.) == channels


def test_supply_binding_and_selective_revision(tmp_path):
    d = split()
    changed = d.assign({("stage/rear", "trim"): StaticDrive(13.)})
    assert list(changed.table().voltages_v(0.).values()) == [13., -10.]
    assert list(d.table().voltages_v(0.).values()) == [12., -9.]
    partial = d.assign({("stage/front", "bias"): None})
    assert partial.wiring.preview(partial.channels).voltages_v(0.) == {("stage/rear", "bias"): 12.}
    with pytest.raises(ValueError):
        partial.table()
    draft = tmp_path / "incomplete.msd.json"
    partial.save(draft)
    snapshot = inspect_model(draft)
    settings = snapshot.read(("drives",)).items["drives"]
    assert settings.missing == {("stage/front", "bias")} and not hasattr(settings, "voltages_v")
    opened = Document.selected(snapshot, "design", "drives")
    assert opened.channels == partial.channels and opened.wiring == d.wiring
    with pytest.raises(ValueError):
        opened.table()
    key = "stage/rear", "platform"
    floating = Document(replace(d.design, platform=key), dict(d.channels) | {key: StaticDrive(-1000.)})
    assert list(floating.table().voltages_v(0.).values()) == [-988., -1009.]
    path = tmp_path/"instrument.msd.zip"
    save_package(path, Contents(dict(design=floating.design, drives=floating.table(), notes="source")))
    directory = inspect_model(path)
    assert "notes" in directory.items
    opened = Document.selected(directory, "design", "drives")
    assert opened.table().voltages_v(0.) == floating.table().voltages_v(0.)
    with pytest.raises(FileExistsError):
        opened.save(path)
    with pytest.raises(ValueError):
        Document(tandem().design, opened.channels)
    for scope in ("geometry", "design", "document"):
        dst = tmp_path/(scope+".msd.json")
        opened.save(dst, scope=scope)
        directory = inspect_model(dst)
        if scope == "document":
            assert Document.selected(directory, "design", "drives").wiring == opened.wiring
        else:
            new = Document.selected(directory)
            assert not new.channels
            assert len(new.assembly.solids("Model").members) == 3
            if scope == "geometry":
                with pytest.raises(ValueError):
                    new.electrical()
    old = document(d.design)
    for m in old["definitions"].values():
        if m["type"] == "assembly":
            m["version"] = 1
            del m["data"]["platform"]
    assert restore(old).platform is None


def test_movable_step_and_software_inputs(tmp_path):
    doc = split()
    geo = doc.electrical()[0]
    for mode in ("assembly", "package", "parts"):
        out = tmp_path/("instrument.step" if mode == "assembly" else mode)
        deliver(doc, out, "STEP", mode=mode)
        moved = out.rename(tmp_path/("new "+out.name))
        cold_read(moved, geo)
        assert len(source_members(moved if moved.is_file() else moved/"assembly.step")) == 3
    step = tmp_path/"new instrument.step"
    for physical in (True, False):
        item = deliver(doc, tmp_path/f"front-{physical}.step", "STEP",
                       selected={("stage/front", "plate")}, physical=physical)
        assert len(source_members(item)) == 1
    with pytest.raises(ValueError):
        deliver(doc, tmp_path/"empty.step", "STEP", selected=set())
    bindings = {}
    version = bind_step(bindings, "source", step)
    blank = shape_example("Box")
    shape = ExactSolid("source", version, next(iter(source_members(step))))
    ext = Document(replace(blank, bodies=(replace(blank.bodies[0], shape=shape),)))
    assert len(placed_solids(ext.assembly.solids("Model"), sources=verified_paths(bindings, ext))) == 1
    with pytest.raises(ValueError, match="Reconnect"):
        verified_paths({}, ext)
    step.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verified_paths(bindings, ext)
    gap = geometry_relations(placed_solids(geo), cross_instance_only=False)[2]
    assert gap[0] == pytest.approx(.002)
    kwargs = dict(origin_m=(-.02,)*3, extent_m=(.04,)*3, pitch_m=.00025, window_s=(0., 4e-6))
    for label in ("SIMION", "SIMION + STL"):
        p = deliver(doc, tmp_path/label, label, deflection_m=1e-5, **kwargs)
        moved = p.rename(tmp_path/("moved "+label))
        gem = (moved/"geometry.gem").read_text()
        assert str(tmp_path).replace("\\", "/") not in gem
        assert ("stl(" in gem) == label.endswith("STL")
        assert all(f'stl("{f.name}")' in gem for f in moved.glob("*.stl"))
        assert not (moved/"drive.lua").exists()
        assert " = -9 V" in (moved/"README.md").read_text()
    with pytest.raises(ValueError):
        deliver(doc.assign({("stage/rear", "trim"): None}), tmp_path/"invalid", "SIMION", **kwargs)
    assert not (tmp_path/"invalid").exists()
    kwargs.update(origin_m=(-.02,)*3, extent_m=(.04, .04, .1))
    rf = RFDrive(50., Sweep(0., 2e-6, 1e6, 2e6), stop_s=2e-6)
    d = tandem().assign({("front", "rf"): Segments((2e-6,), (rf, Ramp(2e-6, 3e-6, 0., 10., "linear"))),
                         ("front", "dc"): PulseDrive(7., 2e-6, 3e-6),
                         ("rear", "dc"): SampledDrive(np.array([0., 4e-6]), np.array([-3., 1.]), 0.,
                                                      0., None, "linear", "reject", 1)})
    assert d.table().voltages_v(2e-6)["front", "even"] == 7.
    for label in ("SIMION", "COMSOL"):
        p = deliver(d, tmp_path/("dynamic"+label), label, java=True, **kwargs)
        p = p.rename(tmp_path/("move "+label))
        assert not any(f.suffix in {".mph", ".iob", ".pa0"} for f in p.iterdir())
        if label == "SIMION":
            lua = (p/"drive.lua").read_text()
            assert "function segment.fast_adjust()" in lua and "sample_table" in lua
        else:
            assert {"parameters.txt", "variables.txt"} <= {f.name for f in p.iterdir()}
            assert {"input.properties", "GeometryRun.java"} == {f.name for f in (p/"java").iterdir()}
            assert len(list(p.glob("*.txt"))) >= 3
            assert "ms_V1" in (p/"variables.txt").read_text()
            cold_read(p, d.electrical()[0])
