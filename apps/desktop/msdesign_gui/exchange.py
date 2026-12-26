"""Choose a delivery from edited inputs or one saved job. Receiving needs neither."""
from pathlib import Path

from PySide6 import QtCore as C, QtWidgets as W

from msdesign.adapters.desktop import file_stamp
from msdesign.application import jobs, projects
from .conditions import note
from .editors import button, choice, panel

_FILTER = "MSDesign project package (*.msproj.zip)"


def exchange(workbench):
    window = workbench.w
    dialog = W.QDialog(window)
    dialog.setWindowTitle("Exchange projects and results")
    dialog.resize(540, 480)
    source = choice(["Current edits"])
    job = workbench.queue.currentData()
    if job:
        source.addItem("Job selected in Jobs   /   " + Path(job).name)
    content = choice(["Design and checked conditions", "Design only", "No inputs"])
    conditions = W.QListWidget()
    studies = W.QCheckBox("Include sweeps and optimization")
    studies.setChecked(True)
    history = W.QCheckBox("Include all saved revisions and their conditions")
    result = choice(["No report", "Recorded field probes only", "Result snapshot"])
    ids = W.QLineEdit()
    ids.setPlaceholderText("Trajectory IDs separated by commas (blank for all)")
    saved = None

    def enable():
        inputs = content.currentIndex() == 0
        for widget in (conditions, studies, history):
            widget.setEnabled(inputs)
        result.setEnabled(saved is not None)
        ids.setEnabled(result.currentIndex() == 2)

    def populate():
        nonlocal saved
        saved = None
        conditions.clear()
        result.setCurrentIndex(0)
        enable()
        if source.currentIndex():
            saved = jobs.snapshot(Path(job))
        names = saved["conditions"] if saved else workbench.named
        active = saved["active"] if saved else getattr(workbench, "active", "Base")
        for name in dict.fromkeys((active, *names)):
            item = W.QListWidgetItem(name, conditions)
            item.setCheckState(C.Qt.Checked if name == active else C.Qt.Unchecked)
        enable()

    def send():
        record = None
        names = ()
        if content.currentIndex() != 2:
            record = saved if source.currentIndex() else workbench.snapshot()
            if content.currentIndex() == 0:
                names = [conditions.item(i).text() for i in range(conditions.count())
                         if conditions.item(i).checkState() == C.Qt.Checked]
                if not names:
                    raise ValueError("Check at least one condition")
        if not record and not result.currentIndex():
            raise ValueError("Select inputs or a completed job report")
        path = W.QFileDialog.getSaveFileName(dialog, "New project package", "Study.msproj.zip", _FILTER)[0]
        if not path:
            return
        field = result.currentIndex() == 1
        selection = ids.text().strip() if ids.isEnabled() else ""
        tracks = tuple(map(int, selection.split(","))) if selection else None
        report = None
        if result.currentIndex():
            report = jobs.result(Path(job), only=projects.FIELD_KEYS if field else None)
            report.update(source_job=Path(job).name, source_condition=saved["active"])
        projects.save_bundle(path, record, names=names, include_search=studies.isChecked(),
                             include_revisions=history.isEnabled() and history.isChecked(),
                             steps={k: v[0] for k, v in window.sources.items()},
                             report=report, field_only=field, track_ids=tracks)
        window.statusBar().showMessage(f"Saved {path}", 8000)
        dialog.accept()

    def receive():
        path = W.QFileDialog.getOpenFileName(dialog, "Receive project package", "", _FILTER)[0]
        if not path:
            return
        target = W.QFileDialog.getSaveFileName(dialog, "Name a new folder", "", "Folder name (*)")[0]
        if not target:
            return
        files, steps = projects.open_bundle(path, target)
        dialog.accept()
        window.sources.update({key: (p, file_stamp(p)) for key, p in steps.items()})
        if "study.msproj.json" in files:
            workbench.open(files["study.msproj.json"])
        if "design.msd.json" in files:
            window.open_file(files["design.msd.json"])
        if "result.h5" in files:
            workbench.show(report=files["result.h5"])
            data = workbench.results.result
            if data.get("trajectory_ids"):
                workbench.tip.setText("Detached report. Trajectories are a selection. Metrics use the full population.")

    source.currentIndexChanged.connect(lambda: workbench.guard(populate))
    content.currentIndexChanged.connect(enable)
    result.currentIndexChanged.connect(enable)
    populate()
    W.QVBoxLayout(dialog).addWidget(panel(
        [button("Receive package…", lambda: workbench.guard(receive)), None],
        note("Receive into a new folder. Reports open independently. No jobs or permissions are installed."),
        [W.QLabel("Send from"), source], content, conditions, studies, history,
        note("Selected inputs include their STEP files and field maps. To include results, select a completed "
             "job in Jobs first. Only saved probe samples travel, without solver files."),
        result, ids, note("Trajectory selection keeps all births, events, end states and population metrics."),
        [None, button("Cancel", dialog.reject), button("Save package…", lambda: workbench.guard(send))]))
    dialog.exec()
