"""Exercise the actual Qt controllers, CAD worker and selection without any vendor runtime."""
from dataclasses import replace
from time import monotonic, sleep

import numpy as np
import pytest

pytest.importorskip("msdesign_gui")
pytest.importorskip("PySide6")
from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtTest import QTest

from msdesign.assemblies.assembly import geometry_only
from msdesign.fields.drive import PulseDrive, StaticDrive
from msdesign_gui.application import Window
from msdesign_gui.editors import ControlPoints, Inputs, numbers
from msdesign_gui.examples import COMPONENTS, analyzer, return_guide, split, tandem
from msdesign_gui.document import Document
from msdesign_gui.inspection import input_changes, installation_changes


def test_local_profiles_followers_and_normalized_dimensions():
    app = W.QApplication.instance() or W.QApplication([])
    inputs, pair = Inputs(), tandem()
    inputs.set_object(pair.design.extract("front"))
    picker = inputs.findChild(W.QComboBox)
    picker.textActivated.emit("rod_0")
    profile = next(box for box in inputs.findChildren(W.QComboBox) if box.findText("Ellipse") >= 0)
    profile.textActivated.emit("Ellipse")
    inputs.entries["changes", "rod_0", "profile", "radial_m"][0].setText(1, "0.9")
    inputs.entries["segments", 0, "stop_m"][0].setText(1, "32")
    updated = pair.replace_part("front", inputs.candidate())
    assert updated.design.extract("front").changes[0].profile.radial_m == .0009
    assert not updated.design.extract("rear").changes
    assert list(installation_changes(pair.assembly, updated.assembly)) == ["Edited front", "Moved rear"]
    profile.textActivated.emit("Inherit")
    assert inputs.candidate().changes[0].profile is None
    inputs.set_object(COMPONENTS["MR analyzer"]())
    item, _, scale, _ = inputs.entries["optics", "outer", "shape", "lower", "control_points_m"]
    assert scale == 1 and item.text(2) == "1" and item.text(0) == "Control points"
    curve = inputs.original.optics.outer.shape.lower
    dialog = ControlPoints(inputs, curve, item.text(2), scale)
    assert dialog.value() == curve
    dialog.reject()
    inputs.entries["optics", "outer", "height_m"][0].setText(1, "9")
    assert inputs.candidate().optics.outer.height_m == .009
    app.processEvents()


def test_editor(tmp_path, monkeypatch):
    app = W.QApplication.instance() or W.QApplication([])
    win = Window(settings=C.QSettings(str(tmp_path/"view.ini"), C.QSettings.IniFormat))
    win.resize(1250, 780)
    win.show()

    def ready():
        limit = monotonic()+40
        while win.jobs and monotonic() < limit:
            app.processEvents()
            sleep(.01)  # Release the GIL for the CAD worker during lazy imports.
        app.processEvents()
        assert not win.jobs and not win.error
        assert win.scene.ready

    try:
        ready()
        assert len(win.scene.solids) == 8
        canvas = win.scene.view.interactor
        camera = win.scene.view.camera
        eye, center, scale = np.array(camera.position), np.array(camera.focal_point), camera.parallel_scale
        start = canvas.rect().center()
        QTest.mousePress(canvas, C.Qt.LeftButton, C.Qt.ShiftModifier, start)
        QTest.mouseMove(canvas, start+C.QPoint(40, 20))
        QTest.mouseRelease(canvas, C.Qt.LeftButton, C.Qt.ShiftModifier, start+C.QPoint(40, 20))
        assert not np.allclose(eye, camera.position)
        assert np.allclose(camera.position-eye, camera.focal_point-center)
        assert not win.selected and camera.parallel_scale == scale
        win.scene.fit()
        win.views.setCurrentIndex(1)
        assert len(win.connections.bodies) == 8
        assert len(win.connections.groups) == len(win.circuit.feeds)
        win.scopes.setCurrentIndex(1)
        assert win.scope == "front" and len(win.connections.bodies) == 4
        assert sum(a.visibility for a in win.scene.actors.values()) == 4
        win.views.setCurrentIndex(2)
        all_front = set(win.signals)
        assert len(all_front) == len(win.connections.keys) + len(win.connections.groups)
        win.focus({("front", "rod_1")})
        assert len(win.connections.groups) == 1 and set(win.signals) < all_front
        win.clear.click()
        assert set(win.signals) == all_front
        win.back.click()
        assert not win.scope and len(win.connections.bodies) == 8 and all_front < set(win.signals)
        win.views.setCurrentIndex(0)
        win.scene.view.camera.parallel_scale = .032
        win.remember_camera()
        win.scene.fit()
        win.restore_camera()
        assert win.scene.view.camera.parallel_scale == .032
        original = win.doc
        entry = win.editor.entries[("aperture_m",)][0]
        entry.setText(1, "-4")
        with pytest.raises(ValueError):
            win.apply()
        assert win.doc is original
        entry.setText(1, "3.5")
        win.shared.setChecked(True)
        win.apply()
        ready()
        assert win.stack.count() == 1
        assert win.doc.design.extract("front") is win.doc.design.extract("rear")
        assert win.doc.design.extract("rear").aperture_m == pytest.approx(.0035)
        assert any("0.003 -> 0.0035" in line for line in input_changes(original, win.doc))
        win.stack.undo()
        ready()
        assert win.doc is original
        win.stack.redo()
        ready()
        rear = win.scene.actors["rear", "rod_1"]
        win.editor.entries[("aperture_m",)][0].setText(1, "4")
        win.apply()
        ready()
        assert win.scene.actors["rear", "rod_1"] is rear
        assert win.doc.design.extract("rear").aperture_m == pytest.approx(.0035)
        processor = COMPONENTS["Processor"]()
        win.load(Document(processor), None)
        ready()
        tree = win.editor
        changes, = tree.findItems("Local changes", C.Qt.MatchExactly)
        picker = tree.itemWidget(changes, 1)
        assert not changes.childCount() and picker.findText("pull") >= 0
        assert all(picker.findText(k) < 0 for k in ("end", "entrance", "high_shield", "low_shield"))
        assert ("part", "split_insulator") in win.doc.assembly.mechanical_keys
        y, z = [tree.entries["shield_half_size_m", i][0] for i in (0, 1)]
        assert [(item.text(0), float(item.text(1))) for item in (y, z)] == [
            ("Shield inside Y", 6.), ("Shield inside Z", 6.)]
        assert float(tree.entries["blade_half_width_m",][0].text(1)) == 2.
        assert not tree.entries["split_half_gap_m",][0].parent().isExpanded()
        y.setText(1, "8")
        z.setText(1, "6.4")
        with monkeypatch.context() as patch:
            patch.setattr(W.QInputDialog, "getItem", lambda *args: ("µm", True))
            tree.special(y, 2)
        assert float(y.text(1)) == 8000. and y.text(2) == "µm"
        tree.entries["shield_thickness_m",][0].setText(1, "0.7")
        assert tree.candidate().frames["extraction"].translation_m[1] == pytest.approx(.0047)
        win.preview_inputs()
        rows = [tree.derived.child(i) for i in range(tree.derived.childCount())]
        assert tree.derived.text(1) == "Draft" and all(not r.flags() & C.Qt.ItemIsEditable for r in rows)
        assert any("pressure_split XYZ" in r.text(0) for r in rows)
        assert any("extraction XYZ" in r.text(0) and "4.7" in r.text(0) for r in rows)
        QTest.keyClick(picker, C.Qt.Key_Down)
        picker.setCurrentIndex(picker.findText("pull")-1)
        QTest.keyClick(picker, C.Qt.Key_Down)
        assert tree.changed() and picker.findText("pull") < 0
        tree.entries["changes", "pull", "edge_sag_m"][0].setText(1, "0.1")
        position = tree.entries["changes", "pull", "adjustment", "translation_m"][0]
        with monkeypatch.context() as patch:
            patch.setattr("msdesign_gui.editors.pose_dialog",
                          lambda _, pose: replace(pose, translation_m=(0., .00002, 0.)))
            tree.itemWidget(position.parent(), 1).click()
        tree.itemWidget(changes.child(0), 1).click()
        assert not processor.changes
        win.apply()
        ready()
        edit, = win.doc.design.changes
        assert edit.name == "pull" and edit.edge_sag_m == .0001
        assert tuple(edit.adjustment.translation_m) == (0., .00002, 0.)
        changes, = tree.findItems("Local changes", C.Qt.MatchExactly)
        tree.itemWidget(changes.child(0), 1).click()
        assert tree.changed() and not tree.candidate().changes
        win.apply()
        ready()
        assert win.doc.design == replace(processor, shield_half_size_m=(.004, .0032), shield_thickness_m=.0007)
        win.stack.undo()
        ready()
        assert win.doc.design.changes == (edit,) and not tree.changed()
        tree.entries["changes", "pull", "edge_sag_m"][0].setText(1, "1.5")
        win.reset_editor()
        assert tree.candidate().changes == (edit,) and not tree.changed()
        win.load(Document(COMPONENTS["Microchannel plate"]()), None)
        ready()
        body, = win.scene.solids
        groups, feeds = win.circuit.scope({body})
        assert groups == feeds == [(body[0], "input"), (body[0], "output")]
        win.commit("Bias", win.doc.assign(dict(zip(feeds, (StaticDrive(-800.), StaticDrive(0.))))))
        win.mode.setCurrentText("Potential")
        assert win.circuit.groups[body] is None
        win.load(split(), None)
        ready()
        cad = win.scene.solids
        key = ("stage/rear", "trim")
        win.commit("Trim", win.doc.assign({key: StaticDrive(13.)}))
        win.mode.setCurrentText("Potential")
        assert win.scene.solids is cad
        assert list(win.volts.values()) == [13., -10.]
        row = win.circuit.tables[2].topLevelItem(0)
        win.circuit.tables[2].itemClicked.emit(row, 0)
        assert len(win.selected) == 3
        assert win.inputs == {key}
        win.scene.pick(win.scene.actors["stage/front", "plate"])
        assert win.selected == {("stage/front", "plate")}
        assert len(win.circuit.tables[2].selectedItems()) == 2
        win.isolate()
        assert sum(a.visibility for a in win.scene.actors.values()) == 1
        win.reveal()
        win.mount_tabs.setCurrentIndex(1)
        assert win.section.figure.axes[0].collections
        win.mount_tabs.setCurrentIndex(0)
        win.views.setCurrentIndex(1)
        assert len(win.connections.groups) == 2
        win.set_scope("stage/rear")
        assert win.connections.groups == [("stage/rear", "bias")]
        win.set_scope("")
        win.focus(set(win.body_nodes))
        win.views.setCurrentIndex(2)
        win.quantity.setCurrentText("Difference")
        assert np.all(win.wave.figure.axes[0].lines[0].get_ydata() == 23.)
        win.views.setCurrentIndex(0)
        win.load(Document(analyzer()), None)
        ready()
        assert win.edit_path == ""
        win.focus({k for k in win.body_nodes if k[0] == "outer"})
        win.editor.entries[("common_opening_m",)][0].setText(1, "5")
        win.preview_inputs()
        assert "9.5 mm" in win.preview.text()
        win.apply()
        ready()
        assert win.doc.assembly.extract("outer_opposite").gap_m == .005
        curve = win.doc.design.optics.outer.lower
        dialog = ControlPoints(win, curve)
        dialog.table.item(1, 1).setText("32")
        assert dialog.value().control_points_m[1][1] == pytest.approx(.032)
        dialog.reject()
        assert numbers("-9 5", 2, .001) == (-.009, .005)
        assert numbers("5 9", 2, 1e-6) == (5e-6, 9e-6)
        inputs = Inputs()
        inputs.set_object(COMPONENTS["Ionization cell"]())
        gap = inputs.entries["half_gap_m",][0]
        assert float(gap.text(1)) == 10.
        gap.setText(1, "12")
        assert inputs.candidate().half_gap_m == .006
        inputs.set_object(COMPONENTS["Hyperbolic quadrupole"]())
        assert ("sizing", "aperture_m") not in inputs.entries
        inputs.entries["aperture_m",][0].setText(1, "3.1")
        assert inputs.candidate().aperture_m == pytest.approx(.0031)
        inputs.set_object(COMPONENTS["Orthogonal accelerator"]())
        inputs.entries["plate_size_m",][0].setText(1, "[12, 8]")
        inputs.entries["aperture_size_m",][0].setText(1, "[6, 4]")
        assert inputs.candidate().planes[0].half_widths_m == (.003, .002)
        inputs.entries["plate_size_m",][0].setText(1, "[12]")
        inputs.entries["aperture_size_m",][0].setText(1, "[6]")
        inputs.entries["port_size_m",][0].setText(1, "[3]")
        inputs.entries["shield_gap_m",][0].setText(1, "1.5")
        inputs.entries["shield_thickness_m",][0].setText(1, "0.75")
        circular = inputs.candidate()
        assert circular.bodies[-1].shape.radius_m == pytest.approx(.00825)
        assert circular.bodies[-2].shape.tools[0].radius_m == pytest.approx(.0075)
        assert circular.planes[0].radius_m == .003
        assert circular.port_size_m == (.003,)
        for part in ("Stripe", "Prism"):
            inputs.set_object(COMPONENTS[part]())
            inputs.entries["end_bridge_m",][0].setText(1, "1")
            if part == "Stripe":
                inputs.entries["extend_end_m",][0].setText(1, "3")
                assert inputs.candidate().physical_profile.lower.control_points_m[-1][0] == pytest.approx(.083)
            assert len(inputs.candidate().electrodes) == (1 if part == "Stripe" else 3)
            inputs.entries["end_bridge_m",][0].setText(1, "0")
            assert len(inputs.candidate().electrodes) == (2 if part == "Stripe" else 4)
        win.load(Document(circular), None)
        ready()
        for grid in win.doc.assembly.ideal_grids:
            mesh = win.scene.meshes[grid.plane.key]
            radii = np.linalg.norm(mesh.points-grid.plane.center_m, axis=1)
            assert radii.min() == pytest.approx(0., abs=1e-10)
            assert radii.max() == pytest.approx(.003)
        bare = geometry_only(split().design.extract("stage/front"))
        inputs.set_object(bare)
        inputs.entries[("group",)][0].setText(1, "bias")
        wired = inputs.candidate()
        assert wired.group == "bias" and bare.group is None
        inputs.set_object(wired)
        inputs.entries[("group",)][0].setText(1, "null")
        assert inputs.candidate() == bare
        inputs.set_object(PulseDrive(7., 4e-6, 8e-6))
        inputs.entries[("start_s",)][0].setText(1, "5")
        pulse = inputs.candidate()
        assert pulse.start_s == 5e-6
        win.load(split().assign({key: pulse}), None)
        ready()
        win.cursor.setValue(5.)
        assert win.volts["stage/rear", "bias"] == 7.
        win.cursor.setValue(8.)
        assert win.volts["stage/rear", "bias"] == 0.
        win.load(return_guide(), None)
        ready()
        win.layers["Design curves"].setChecked(True)
        assert win.scene.curves["guide"].visibility
        for i in (1, 2):
            win.perspective.setCurrentIndex(i)
            win.select_index(win.index.topLevelItem(0).child(0), 0)
            assert win.selected
        win.perspective.setCurrentIndex(0)
        win.axis.setCurrentIndex(3)
        win.offset.setValue(49.7)
        win.mount_tabs.setCurrentIndex(1)
        win.clip.setChecked(True)
        assert len(win.section.figure.axes[0].collections) == 8
        win.mount_tabs.setCurrentIndex(0)
        win.clip.setChecked(False)
        win.load(tandem(), None)
        ready()
        win.cursor.setValue(.25)
        assert win.volts["front", "even"] == pytest.approx(105.)
        for value in (.004, .005, .006):
            win.apply_part(replace(win.editor.original, aperture_m=value))
        ready()
        assert win.doc.design.extract("front").aperture_m == .006
        assert win.stack.count() == 1
        assert win.scene.ready
        win.load(Document(None), None)
        assert not win.scene.solids and not win.tree.topLevelItemCount()
    finally:
        win.stack.setClean()
        win.reset_editor()
        win.close()
        app.processEvents()
