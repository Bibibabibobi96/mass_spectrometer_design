"""Exercise the actual Qt controllers, CAD worker and selection without any vendor runtime."""
from dataclasses import replace
from time import monotonic

import numpy as np
import pytest

pytest.importorskip("msdesign_gui")
pytest.importorskip("PySide6")
from PySide6 import QtWidgets as W
from PySide6.QtTest import QTest

from msdesign.fields.drive import PulseDrive, StaticDrive
from msdesign_gui.application import Window
from msdesign_gui.editors import ControlPoints, Inputs, numbers
from msdesign_gui.examples import analyzer, split, tandem
from msdesign_gui.document import Document


def test_editor():
    app = W.QApplication.instance() or W.QApplication([])
    win = Window()
    win.resize(1250, 780)
    win.show()

    def ready():
        limit = monotonic()+40
        while win.jobs and monotonic() < limit:
            QTest.qWait(20)
        app.processEvents()
        assert not win.jobs and not win.error
        assert win.scene.ready

    try:
        ready()
        assert len(win.scene.solids) == 8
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
        win.views.setCurrentIndex(1)
        assert win.section.figure.axes[0].collections
        win.focus(set(win.body_nodes))
        win.views.setCurrentIndex(2)
        win.quantity.setCurrentText("Difference")
        assert np.all(win.wave.figure.axes[0].lines[0].get_ydata() == 23.)
        win.views.setCurrentIndex(0)
        win.load(Document(analyzer()), None)
        ready()
        assert win.edit_path == ""
        curve = win.doc.design.optics.outer.lower
        dialog = ControlPoints(win, curve)
        dialog.table.item(1, 1).setText("32")
        assert dialog.value().control_points_m[1][1] == pytest.approx(.032)
        dialog.reject()
        assert numbers("-9 5", 2, .001) == (-.009, .005)
        assert numbers("5 9", 2, 1e-6) == (5e-6, 9e-6)
        waveform = Inputs()
        waveform.set_object(PulseDrive(7., 4e-6, 8e-6))
        waveform.entries[("start_s",)][0].setText(1, "5")
        pulse = waveform.candidate()
        assert pulse.start_s == 5e-6
        win.load(split().assign({key: pulse}), None)
        ready()
        win.cursor.setValue(5.)
        assert win.volts["stage/rear", "bias"] == 7.
        win.cursor.setValue(8.)
        assert win.volts["stage/rear", "bias"] == 0.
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
