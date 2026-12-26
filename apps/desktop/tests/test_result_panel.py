"""Inspect propagated and reopened desktop results, including unpaired members."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("msdesign_gui")
pytest.importorskip("PySide6")
from PySide6 import QtCore as C, QtWidgets as W

from msdesign.application.cases import CASES
from msdesign.application.conditions import Study, axial_example
from msdesign.application.diagnostics import paired
from msdesign.application.simulation import run
from msdesign.application.studies import Search, explore
from msdesign.store.codecs.report import read_report, write_report
from msdesign_gui.analysis import ResultsPanel
from msdesign_gui.examples import COMPONENTS
from msdesign_gui.search import edit_rows


def test_review_and_compare_reopened_results(tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    design, drives, study = axial_example()
    retained = run(design, drives, replace(study, analysis={"mode": "counts"}))
    path = tmp_path/"results.h5"
    write_report(path, retained)
    result = read_report(path)
    panel = ResultsPanel()
    panel.set_result(result, "Baseline")
    short = run(design, drives, replace(study, duration_s=5e-7))
    panel.compare(short, "Short")
    columns = panel.model.columns
    window = columns["Metric"].index("Window transmission (weighted)")
    final = columns["Metric"].index("Final transmission")
    assert columns["B · Short"][window] == 0. and columns["B · Short"][final] == "Pending"
    assert columns["A · Baseline"][final] == 1. and "final_transmission" not in short["metrics"]
    panel.compare({"metrics": {"transmission": 0.}}, "Earlier")
    assert panel.model.columns["B · Earlier"][final] == "Not reported"
    panel.compare(retained, "Reopened")
    for name in ("Births", "Trajectories", "Arrivals", "Crossings", "End states", "Paired arrivals"):
        panel.view.setCurrentText(name)
        assert panel.model.rowCount() >= 4, panel.info.text()
    np.testing.assert_equal(panel.model.columns["B − A (ns)"], np.zeros(4))
    panel.view.setCurrentText("Probes")
    assert panel.model.rowCount() == 3 and "RMS difference 0" in panel.info.text()
    panel.quantity.setCurrentText("Force on test charge")
    np.testing.assert_allclose(panel.model.columns["Z (N)"], result["charge_c"]*result["electric_v_m"][0,:,2])
    panel.view.setCurrentText("Trajectories")
    selected = []
    panel.picked.connect(selected.append)
    panel.select_particle(3)
    panel._select(0)
    assert selected == [3] and set(panel.model.columns["Particle ID"]) == {3}
    missing = dict(result, hit_id=result["hit_id"][1:], hit_time_s=result["hit_time_s"][1:])
    members, delta = paired(result, missing)
    assert len(members.only_left_ids) == 1 and len(delta) == 3
    with pytest.raises(ValueError, match="birth population"):
        paired(result, dict(result, weight=result["weight"]*2))
    with pytest.raises(ValueError, match="surface"):
        paired(result, dict(result, hit_plane=dict(result["hit_plane"], radius_m=1.)))
    search = Search(values=(8., 10., 8.), extra=({"parameter": "source.mass_u", "values": [80., 100., 2000.]},),
                    constraints=({"metric": "mean_time_s", "upper": 8.5e-7},))
    write_report(tmp_path/"scan.h5", explore(design, drives, study, search))
    panel.set_result(read_report(tmp_path/"scan.h5"))
    assert panel.view.currentText() == "Candidates" and panel.model.rowCount() == 9
    assert panel.model.columns["Reused row"] == [None]*6+[1, 2, 3]
    assert panel.model.columns["Eligible"][:3] == [True, False, None]
    assert panel.model.columns["Best"] == [True, False, False, True, True, False, True, False, False]
    assert "mean_time_s ≤ 8.5e-07" in panel.info.text() and "4 tied rows" in panel.info.text()
    assert "No error bounds applied" in panel.info.text() and "unresolved (3)" in panel.info.text()
    panel.x.setCurrentText("source.mass_u")
    assert panel.model.columns[panel.x.currentText()] == [80., 100., 2000.]*3
    pending = Search(parameter="source.mass_u", values=(2000.,), metric="final_transmission")
    panel.set_result(explore(design, drives, study, pending))
    assert "Eligibility unresolved" in panel.info.text() and "★ best" not in panel.info.text()
    assert "No paired X and Y" in panel.figure.axes[0].texts[0].get_text()
    panel.y.setCurrentText("transmission")
    assert not panel.figure.axes[0].texts
    panel.set_result(run(design, drives, replace(study, action="voltages")))
    assert panel.view.currentText() == "Voltages" and panel.model.rowCount() == study.samples
    np.testing.assert_equal(panel.model.columns["Entrance/Bias (V)"], np.full(study.samples, 10.))
    design, drives, study = CASES["R06 Axial OA and two-stage reflection"]()
    panel.set_result(run(design, drives, study))
    panel.view.setCurrentText("Grid crossings")
    panel.select_particle(1)
    grid = panel.model.columns["Group"] == "mirror/entry_grid"
    assert list(panel.model.columns["Grid"][grid]) == ["mirror/entrance"]*2
    assert list(panel.model.columns["Direction"][grid]) == [1, -1]
    panel.view.setCurrentText("Crossings")
    assert panel.model.rowCount() == 1
    search = Search(parameter="design.half_gap_m", values=(.0045, .005), metric="size_x_m")
    report = explore(COMPONENTS["Ionization cell"](), None, Study(action="geometry"), search)
    write_report(tmp_path/"cell.h5", report)
    panel.set_result(read_report(tmp_path/"cell.h5"))
    assert panel.model.columns["design.half_gap_m · Cell gap X (mm)"] == [9., 10.]
    assert panel.view.findText("Trajectories") < 0 and "transmission" not in panel.info.text()
    app.processEvents()
    panel.close()


def test_pareto_editor_keeps_the_report_bound_to_the_retained_row():
    app = W.QApplication.instance() or W.QApplication([])
    panel = ResultsPanel()

    def add_goal():
        dialog = app.activeModalWidget()
        next(b for b in dialog.findChildren(W.QPushButton) if b.text() == "Add row").click()
        table = dialog.findChild(W.QTableWidget)
        table.cellWidget(0, 0).setCurrentText("max_abs_voltage_v")
        table.cellWidget(0, 1).setCurrentText("min")
        dialog.findChild(W.QDialogButtonBox).button(W.QDialogButtonBox.Ok).click()

    C.QTimer.singleShot(0, add_goal)
    objectives = edit_rows(panel, "objectives", [], "sweep", ())
    assert objectives == [{"metric": "max_abs_voltage_v", "direction": "min"}]
    study = Search(parameter="supply.Entrance/Bias.amplitude_v", values=(10., 12.),
                   metric="mean_time_s", direction="min", objectives=objectives)
    panel.set_result(explore(*axial_example(), study), "Scan")
    assert panel.model.columns["Pareto"] == [True, True]
    assert panel.model.columns["Retained"] == [False, True]
    assert panel.x.currentText() == "mean_time_s" and panel.y.currentText() == "max_abs_voltage_v"
    panel.table.selectRow(0)
    panel.view.setCurrentText("Probes")
    assert "Scan · row 2" in panel.info.text()
    np.testing.assert_allclose(panel.model.columns["Potential (V)"], [10.8, 6., 1.2])
    panel.close()
