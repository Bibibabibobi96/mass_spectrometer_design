"""Drive a real detached study, change drafts and reconnect without issuing another calculation."""
import time

from PySide6 import QtCore as C, QtWidgets as W

from msdesign.application import jobs, projects
from msdesign_gui.application import Window


def test_study_references_round_trip_and_replace_generated_probes(tmp_path):
    from msdesign.application.cases import CASES
    from msdesign_gui.conditions import StudyForms

    app = W.QApplication.instance() or W.QApplication([])
    forms = StudyForms(app)
    design, drives, study = CASES["R04 Tapered octupole"]()
    forms.load(study)
    forms.choices(design, drives, study)
    assert forms.sim.tabText(4) == "References" and forms.sim.isTabVisible(4)
    assert forms.source.controls["rotation"].parentWidget().isHidden()
    assert not forms.sites["probes"].isEnabled()
    assert forms.study({}).resolved(design).plane.radius_m == .002
    plane = forms.sites["plane"]
    plane.activated.emit(plane.findText("A · entrance"))
    forms.set_lab_probes([[0., 0., 0.]])
    assert forms.sites["probes"].isEnabled()
    record = projects.condition(drives, forms.study({}))
    path = tmp_path/"frames.msproj.json"
    projects.save_project(path, projects.project(design, {"Test": record}, "Test"))
    design, drives, loaded, _ = projects.inputs(projects.open_project(path))
    assert loaded.bindings == {"source": ["A", "entrance"], "plane": ["A", "entrance"]}
    assert loaded.plane.radius_m is None and loaded.resolved(design).plane.radius_m == .004
    assert loaded.points_m == [[0., 0., 0.]]
    forms.plane.controls["radius_m"].setText("0.0005")
    assert forms.study({}).resolved(design).plane.radius_m == .0005
    forms.plane.controls["radius_m"].clear()
    assert forms.study({}).resolved(design).plane.radius_m == .004


def test_display_dimensions_and_bound_emission():
    from msdesign.application import diagnostics, emission, studies
    from msdesign.application.conditions import Study
    from msdesign_gui.conditions import StudyForms
    from msdesign_gui.examples import COMPONENTS, crossed_source
    from msdesign_gui.viewport import aperture_surface

    app = W.QApplication.instance() or W.QApplication([])
    forms = StudyForms(app)
    request = studies.Search(parameter="design.half_gap_m", values=(.004, .005), metric="size_x_m",
                             extra=({"parameter": "design.width_m", "values": [.005, .006]},))
    geometry = Study(action="geometry")
    cell = COMPONENTS["Ionization cell"]()
    forms.load(geometry, request)
    forms.choices(cell, None, geometry)
    assert not forms.solve.controls["backend"].isEnabled() and not forms.sim.isTabVisible(1)
    assert "Cell gap X" in forms.search.detail.text() and "mm" in forms.search.detail.text()
    assert forms.search.controls["values"].text() == "[8.0, 10.0]"
    assert "[5.0, 6.0]" in forms.search.controls["extra"].text()
    forms.search.controls["values"].setText("[10, 12]")
    assert forms.search.read()["values"] == [.005, .006]
    assert forms.search.read()["extra"] == request.extra
    forms.search.controls["parameter"].setCurrentText("design.length_m")
    assert forms.search.read()["values"] == [cell.length_m]
    design = crossed_source().design
    emitters, cells = emission.instances(design)
    for follow in (True, False):
        study = emission.electron_study(design, Study(electric="electrodes"), emitter=emitters[0],
                                       cell=cells[0], count=4, follow_emitter=follow)
        forms.load(study)
        forms.choices(design, None, study)
        assert forms.source.controls["rows"].parentWidget().isHidden() is follow
        assert not forms.sites["source"].isEnabled()
        result = diagnostics.preview(forms.study({}), design=design)
        assert len(result["birth_id"]) == 4
        face = diagnostics.recorded_plane(result)
        assert face.radius_m is None and aperture_surface(face).n_points == 4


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
    assert desk.forms.bounds.isChecked()
    assert desk.forms.sites["capture"].currentText() == "ip · trap"
    assert desk.forms.sites["gas"].currentText() == "ip · pressure_split"
    desk.example("R01 Axial plate gap and replay")
    assert desk.forms.electric.controls["axial_z_m"].parentWidget().isHidden()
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
