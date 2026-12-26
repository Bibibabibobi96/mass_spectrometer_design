"""Drive a real detached study, change drafts and reconnect without issuing another calculation."""
import time

from PySide6 import QtCore as C, QtWidgets as W

from msdesign.application import jobs, projects
from msdesign_gui.application import Window


def test_research_desktop(tmp_path, monkeypatch):
    app = W.QApplication.instance() or W.QApplication([])
    win = Window(settings=C.QSettings(str(tmp_path/"preferences.ini"), C.QSettings.IniFormat))
    win.show()
    win.resize(1280, 700)
    app.processEvents()
    assert win.width() <= 1280 and win.height() <= 700
    desk = win.desk
    desk.root = tmp_path/"research"
    monkeypatch.setattr(W.QMessageBox, "question", lambda _, title, *args: W.QMessageBox.Discard
                        if title == "Unsaved revision" else W.QMessageBox.Yes)
    desk.example("R08 COMSOL winding and vacuum map")
    assert desk.forms.fields.currentIndex() == 1
    desk.nav.setCurrentIndex(1)
    assert desk.currents.isVisible() and not win.timebar.isVisible()
    assert win.legend.width() > 0 and win.counts.width() > 0
    desk.example("R05 Two-pressure capture and quench")
    desk.nav.setCurrentIndex(6)
    app.processEvents()
    sim = desk.forms.sim
    assert sim.isTabVisible(3) and sim.tabBar().width() == sim.width()
    desk.example("R01 Axial plate gap and replay")
    source = desk.forms.source.controls["energy_ev"]
    monkeypatch.setattr(W.QInputDialog, "getText", lambda *args: ("Slow", True))
    desk.duplicate()
    source.setText("5")
    desk.remember()
    source.setText("7")
    monkeypatch.setattr(W.QInputDialog, "getItem", lambda *args, **kwargs: ("Slow", True))
    desk.recall()
    assert desk.dirty and float(source.text()) == 5.
    project = tmp_path/"demo.msproj.json"
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args: (str(project), ""))
    desk.save()
    desk.open(project)
    assert list(desk.revisions) == ["Slow"] and float(source.text()) == 5.
    desk.condition.setCurrentIndex(0)
    desk.change()
    assert float(source.text()) == 10.
    for page in range(9):
        desk.nav.setCurrentIndex(page)
        assert desk.page == page
    desk.nav.setCurrentIndex(6)
    desk.preview()
    assert not desk.layers.tools[1].visibleRegion().isEmpty()
    desk.layers.tools[1].click()
    assert "4 births" in desk.layers.detail.text()
    desk.run()
    folder = desk.selected()
    source.setText("6")
    desk.nav.setCurrentIndex(2)
    limit = time.monotonic()+35
    while time.monotonic() < limit and (win.jobs or jobs.status(folder)["state"] in ("queued", "running")):
        app.processEvents()
        time.sleep(.03)
    status = jobs.status(folder)
    assert status["state"] == "completed", status
    submitted = jobs.snapshot(folder)
    assert projects.inputs(submitted)[2].source.energy_ev == 10.
    desk.show()
    assert not desk.layers.actors
    assert desk.results.result["metrics"]["transmission"] == 1.
    assert jobs.start(desk.root, submitted, desk.defaults) == (folder, False)
    desk.dirty = False
    desk.open_inputs()
    desk.show()
    assert desk.layers.actors
    from shutil import copyfile
    detached = tmp_path/"received.h5"
    copyfile(folder/"result.h5", detached)
    desk.show(report=detached)
    assert desk.results.result["metrics"]["transmission"] == 1. and not desk.layers.actors
    assert jobs.folders(desk.root) == [folder]
    table = desk.results.table
    assert table.horizontalHeader().sectionResizeMode(1) == W.QHeaderView.Stretch
    for dark in (True, False):
        win.theme(dark)
        palette = table.palette()
        text = palette.text().color().lightness()
        for row in (palette.base(), palette.alternateBase()):
            assert (text > row.color().lightness()) == dark
    assert win.queue.waitForDone(15000)
    app.processEvents()
    assert win.close()
