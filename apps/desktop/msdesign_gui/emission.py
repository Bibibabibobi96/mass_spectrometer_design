"""Prepare electron and ion conditions. Submission stays in the ordinary job review."""
from PySide6 import QtWidgets as W

from msdesign.application import emission, projects
from .conditions import Form, note, scrolled, tabs
from .editors import button, choice, panel


def open_emission(workbench):
    record = workbench.snapshot()
    design, drives, study, _ = projects.inputs(record)
    emitters, cells = emission.instances(design)
    if not cells or drives is None:
        raise ValueError("Choose a connected crossed EI cell, for example the R07 gun and cell")
    dialog = W.QDialog(workbench.w)
    dialog.setWindowTitle("Electron emission and ion extraction")
    dialog.resize(590, 570)
    emitter, cell = choice(emitters), choice(cells)
    thermal = Form(dict(follow_emitter=True, count=48, temperature_k=2700., offset_m=5.e-6, time_s=0., seed=524,
                        sample_group="five_turn", duration_s=16.e-9, max_step_s=20.e-12))
    gas = Form(dict(density_m3=1.e19, draws=3, seed=509, max_gap_s=1.2e-10, duration_s=1.8e-6, max_step_s=2.e-9))
    job = workbench.selected() if workbench.queue.currentData() else None
    job_name = job.name if job else "none"

    def install(title, result):
        name, ok = W.QInputDialog.getText(dialog, "Add condition", "New condition", text=title)
        if not ok:
            return
        name = name.strip()
        if not name or name in workbench.named:
            raise ValueError("Choose a new, nonempty condition name")
        workbench.named[name] = projects.condition(drives, result)
        workbench.active = name
        workbench.condition.addItem(name)
        workbench.condition.setCurrentText(name)
        workbench.forms.load(result)
        workbench.detection.set_settings(result.analysis)
        workbench.edited()
        workbench.nav.setCurrentIndex(3)
        dialog.accept()

    def emit():
        if not emitter.currentText():
            raise ValueError("Choose an assembly containing a thermal emitter")
        install("Thermal electrons", emission.electron_study(design, study, emitter=emitter.currentText(),
                                                           cell=cell.currentText(), **thermal.read()))

    def ionize():
        ions = emission.from_job(workbench.selected(), record, cell=cell.currentText(), **gas.read())
        formed = emission.contributions(study.resolved(design).source, ions.source, [r[0] for r in ions.source.rows])
        W.QMessageBox.information(dialog, "First ionization estimate",
                                  f"{len(formed)} electrons, {len(ions.source.rows)} weighted ion samples.\n"
                                  f"Estimated N₂⁺ formed per incident electron: {formed.sum():.8g}")
        install("N2+ extraction", ions)

    def extracted():
        count, values = emission.extraction(workbench.selected())
        W.QMessageBox.information(dialog, "Measured aperture crossings",
                                  f"{count} samples crossed the extraction aperture.\n"
                                  f"Weighted N₂⁺ per original electron: {values.sum():.8g}")

    pages = tabs(("1  Emit", panel(note("Clear Regenerate to freeze the initial lab coordinates. "
                                       "Uniform surface flux with relative weights. The launch offset is along "
                                       "the local normal. Check clearance and offset convergence before interpreting losses."),
                                  [W.QLabel("Emitter"), emitter], scrolled(thermal),
                                  button("Create electron condition", lambda: workbench.guard(emit)))),
                 ("2  Ionize", panel(note("Select a completed electron trace in Jobs and open its inputs. "
                                          "Only the first parent-ion channel in cold N₂ is sampled. Number density "
                                          "is in m⁻³. Primary energy fraction is 0.5. Secondary electrons are recorded."),
                                     scrolled(gas), button("Create weighted ion condition", lambda: workbench.guard(ionize)))),
                 ("3  Extract", panel(note("Select the completed ion trace in Jobs. Only first positive crossings "
                                           "through the installed extraction aperture count. All original electrons "
                                           "remain in the denominator."),
                                      button("Read extraction yield", lambda: workbench.guard(extracted)))))
    pages.setCurrentIndex(2 if study.source.state_kind == "secondary" else 1 if study.source.species_name == "electron" else 0)
    W.QVBoxLayout(dialog).addWidget(panel([W.QLabel("Cell"), cell], note(f"Selected job: {job_name}"), pages,
                                          note("Review each new condition in Simulation before submitting. "
                                               "This dialog only prepares inputs and reads saved data.")))
    dialog.exec()
