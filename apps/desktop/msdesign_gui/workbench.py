"""Coordinate the active editor, named conditions and independently owned calculations."""
import json
from pathlib import Path
import sys

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from msdesign.application import cases, jobs, projects
from msdesign.application.conditions import Study
from msdesign.application.studies import Search, proposal
from .analysis import ResultsPanel
from .conditions import Form, StudyForms, note, scrolled, tabs
from .document import Document
from .editors import button, panel
from .layers import Layers
from .maintenance import DataManagement
from .signals import DetectionPanel, SpectraPanel


PAGES = ("Geometry", "Electrical", "Fields", "Particles", "Interactions", "Detection",
         "Simulation", "Sweeps && Optimization", "Analysis")
PROJECT = "MSDesign project (*.msproj.json)"


class Workbench(C.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.w = w = window
        self.loading = True
        self.dirty = False
        self.named = {}
        self.path = self.displayed = None
        self.defaults = jobs.local_defaults()
        self.root = Path(C.QStandardPaths.writableLocation(C.QStandardPaths.DocumentsLocation))/"MSDesign Data"
        if w.settings:
            self.root = Path(w.settings.value("dataRoot", str(self.root)))
            self.defaults.update(json.loads(w.settings.value("programs", "{}")))
        self.forms = f = StudyForms(w)
        self.detection, self.spectra = DetectionPanel(), SpectraPanel()
        self.detection.recorded.connect(self.spectra.set_result)
        self.results = ResultsPanel()
        self.layers = Layers(w.scene)
        self.layers.picked.connect(self.results.select_particle)
        self.results.picked.connect(self.layers.select_particle)
        self.layer_dock = self.dock("Layers", self.layers.controls, C.Qt.LeftDockWidgetArea)
        self.condition = W.QComboBox()
        self.condition.setMinimumWidth(143)
        self.condition.setMaximumWidth(260)
        self.condition.activated.connect(lambda: self.guard(self.change))
        self.nav = W.QTabBar()
        self.nav.setObjectName("pages")
        self.nav.setDrawBase(False)
        for name in PAGES:
            self.nav.addTab(name)
        self.nav.currentChanged.connect(self.switch)
        self.summary = note("")
        self.summary.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.summary.setAlignment(C.Qt.AlignTop)
        self.summary.setMargin(10)
        self.tip = note("")
        self.queue = W.QComboBox()
        self.queue.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.queue.setMinimumContentsLength(34)
        self.queue.currentIndexChanged.connect(self.inspect)
        self.info = note("")
        self.info.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.monitor = self.dock("Jobs", panel(
            [self.queue, self.action("Refresh", self.history), self.action("Open inputs", self.open_inputs),
             self.action("Folder", lambda: G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.selected()))))],
            self.info, [self.action("Open result", self.show), self.action("Compare", lambda: self.show(True)),
                        self.action("Apply candidate…", self.apply), self.action("Open report file…", self.open_report),
                        None, self.action("Stop…", self.stop),
                        self.action("Continue…", self.resume)]), C.Qt.BottomDockWidgetArea)
        self.timer = C.QTimer(self, interval=1200)
        self.timer.timeout.connect(self.inspect)
        run = self.action("Review run…", self.run)
        run.setObjectName("primary")
        self.overview = panel(self.tip, scrolled(self.summary), [self.action("Preview inputs", self.preview),
                              self.action("Show layers", self.layer_dock.show), None, run])
        self.analysis = tabs(("Results", self.results), ("Spectra", self.spectra))
        for item in (self.overview, self.detection, self.analysis):
            w.lower.addWidget(item)
        f.magnets.layout().addWidget(self.action("Export magnetic map…", self.export_magnet))
        self.editors = {2:f.fields, 3:panel(self.action("Emission / EI…", self.emission), scrolled(f.source)),
                        4:scrolled(f.interactions), 6:f.sim,
                        7:panel([f.enable, None, self.action("Add axis…", self.additional_axis)], scrolled(f.search))}
        for item in self.editors.values():
            w.side.addWidget(item)
        self.currents = scrolled(f.magnets.currents)
        w.side.addWidget(self.currents)
        self.current_button = self.action("Coil / wire currents", lambda: w.side.setCurrentWidget(self.currents))
        self.current_button.hide()
        self.cases = dict(cases.CASES)
        if w.bundled:
            self.cases.update(cases.external_cases(Path(sys.executable).parent/"Examples"))
        menu = W.QMenu(w)
        for title in sorted(self.cases):
            menu.addAction(title).triggered.connect(lambda _, key=title: self.guard(lambda: self.example(key)))
        examples = W.QPushButton("Research examples")
        examples.setMenu(menu)
        self.activity = W.QPushButton("Jobs")
        self.activity.clicked.connect(lambda: self.guard(self.history))
        controls = [examples, self.action("Open project…", self.open), self.action("Save project…", self.save),
                    None, W.QLabel("Condition"), self.condition, self.action("Duplicate…", self.duplicate),
                    self.current_button, None, self.action("Layers", self.layer_dock.show),
                    self.activity, self.action("Data", lambda: DataManagement(w, self.root).exec()),
                    self.action("Settings…", self.configure)]
        center = w.takeCentralWidget()
        w.setCentralWidget(panel(controls, self.nav, center))
        for view in (f, self.detection, self.spectra):
            view.changed.connect(self.edited)
        self.loading = False

    def dock(self, title, widget, area):
        dock = W.QDockWidget(title, self.w)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.w.addDockWidget(area, dock)
        dock.hide()
        return dock

    def guard(self, call):
        try:
            return call()
        except Exception as error:
            W.QMessageBox.warning(self.w, "MSDesign", str(error) or type(error).__name__)

    def action(self, title, call):
        return button(title, lambda: self.guard(call))

    def edited(self):
        if not self.loading:
            self.dirty = True
            self.w.title()
            self.invalidate()

    def invalidate(self):
        self.layers.clear()
        self.summary.setText("Inputs changed. Preview the new condition before submitting.")
        if self.displayed:
            self.tip.setText("Analysis still shows the saved result " + self.displayed.name)

    def switch(self, page):
        w = self.w
        if not w.drafts():
            with C.QSignalBlocker(self.nav):
                self.nav.setCurrentIndex(self.page)
            return
        self.page = page
        w.views.setVisible(page == 1)
        with C.QSignalBlocker(w.views):
            w.views.setTabVisible(0, page != 1)
        self.current_button.setVisible(page == 1 and bool(self.forms.magnets.table.rowCount()))
        w.side.setVisible(page not in (5, 8))
        if page < 2:
            w.views.setCurrentIndex(page)
            w.switch_page(page)
        else:
            w.timebar.hide()
            if page in self.editors:
                w.side.setCurrentWidget(self.editors[page])
                self.guard(self.refresh_choices)
            w.lower.setCurrentWidget({5:self.detection, 8:self.analysis}.get(page, self.overview))
            if page in (5, 8):
                w.split.setSizes([245, 510])

    def drives(self):
        doc = self.w.doc
        return doc.wiring.settings(doc.channels) if doc.channels else None

    def refresh_choices(self):
        study = self.forms.study(self.detection.settings())
        if self.page in (6, 7):
            self.forms.choices(self.w.doc.design, self.drives(), study)
        self.summary.setText(self.description(self.snapshot()))

    def emission(self):
        from .emission import open_emission
        open_emission(self)

    def export_magnet(self):
        from msdesign.application.magnetics import save_magnetic_map
        bounds = self.forms.solve.read()["bounds_m"]
        sources = self.forms.magnets.read()
        shape, ok = W.QInputDialog.getText(self.w, "Sample magnetic field",
            f"Domain from Simulation (m)\n{bounds}\nXYZ node counts (interpolation accuracy depends on spacing)",
            text="9 9 33")
        if not ok:
            return
        size = tuple(map(int, shape.split()))
        path, _ = W.QFileDialog.getSaveFileName(self.w, "Save new grid", "", "HDF5 (*.h5)")
        if path:
            def done(data, error):
                if error:
                    W.QMessageBox.warning(self.w, "Magnetic map", str(error))
                else:
                    W.QMessageBox.information(self.w, "Map saved", f"{data['path']}\nFrame: {data['frame']}\n"
                                              f"Basis: {data['basis']}\nUse instead of the original sources.")
            self.w.submit(lambda: save_magnetic_map(path, sources, bounds, size), done)

    def additional_axis(self):
        form = self.forms.search
        inputs = form.read()
        keys = ("values",) if inputs["mode"] == "sweep" else ("lower","upper","start","step","resolution")
        dialog = W.QDialog(self.w)
        dialog.setWindowTitle("Add a joint variable")
        axis = Form(Search, ["parameter", *keys])
        control = form.controls["parameter"]
        taken = {inputs["parameter"], *(a["parameter"] for a in inputs["extra"])}
        available = [control.itemText(i) for i in range(control.count()) if control.itemText(i) not in taken]
        if not available:
            raise ValueError("No further independent variables")
        axis.offer("parameter", available)
        axis.controls["parameter"].setCurrentIndex(0)
        from .editors import buttons
        W.QVBoxLayout(dialog).addWidget(panel(axis, buttons(dialog, axis.read)))
        if dialog.exec():
            form.controls["extra"].setText(json.dumps([*inputs["extra"], dialog.result_value]))
            self.forms.enable.setChecked(True)

    def snapshot(self):
        if not self.w.drafts():
            raise ValueError("Finish the current edit")
        f = self.forms
        inputs = projects.condition(self.drives(), f.study(self.detection.settings()),
                                    Search(**f.search.read()) if f.enable.isChecked() else None)
        self.named[self.active] = inputs
        return dict(projects.project(self.w.doc.design, self.named.copy(), self.active),
                    spectra=self.spectra.settings())

    def reset(self, record=None, path=None):
        if record is not None:
            design, drives, study, search = projects.inputs(record)
        else:
            study, search = Study(), None
        self.loading = True
        try:
            if record is not None:
                self.w.load(Document(design, drives.channels if drives else {}), None)
            else:
                record = {"active":"Base", "conditions":{}}
            self.forms.load(study, search)
            self.detection.set_settings(study.analysis)
            self.spectra.set_settings(record.get("spectra", {}))
            self.active = record["active"]
            self.named = record["conditions"].copy()
            self.path = path
            self.condition.clear()
            self.condition.addItems(list(self.named) or [self.active])
            self.condition.setCurrentText(self.active)
            self.displayed = None
            self.layers.clear()
            self.results.set_result(None)
            self.detection.set_result(None)
            self.spectra.set_result(None)
            self.tip.setText("Preview uses your source, observation aperture and probes. No solver starts.")
            self.summary.setText(f"{self.active}   /   {study.backend.upper()}   /   {study.action.title()}")
            self.page = self.nav.currentIndex()
            self.dirty = False
            self.w.title()
        finally:
            self.loading = False
        self.switch(self.page)

    def change(self):
        target = self.condition.currentText()
        self.condition.setCurrentText(self.active)
        if target != self.active:
            rec = self.snapshot()
            dirty = self.dirty or not self.w.stack.isClean()
            self.reset(dict(rec, active=target), self.path)
            if dirty:
                self.edited()

    def duplicate(self):
        name, ok = W.QInputDialog.getText(self.w, "Duplicate condition", "New name")
        if not ok:
            return
        name = name.strip()
        if not name or name in self.named:
            raise ValueError("Choose a unique nonempty name")
        self.snapshot()
        self.named[name] = self.named[self.active]
        self.active = name
        self.condition.addItem(name)
        self.condition.setCurrentText(name)
        self.edited()

    def example(self, name):
        if self.w.confirm():
            design, table, study = self.cases[name]()
            self.reset(projects.project(design, {name:projects.condition(table, study)}, name))
            self.w.example = name
            self.w.title()
            self.nav.setCurrentIndex(0 if design else 2)

    def open(self, path=None):
        path = path or W.QFileDialog.getOpenFileName(self.w, "Open project", "", PROJECT)[0]
        if path and self.w.confirm():
            self.reset(projects.open_project(path), Path(path))

    def save(self):
        record = self.snapshot()
        path = W.QFileDialog.getSaveFileName(self.w, "Save project", str(self.path or "Study.msproj.json"), PROJECT)[0]
        if path:
            projects.save_project(path, record)
            self.path = Path(path)
            self.dirty = False
            self.w.stack.setClean()
            self.w.title()

    def configure(self):
        dialog = W.QDialog(self.w)
        dialog.setWindowTitle("Local installation and storage")
        dialog.resize(660, 540)
        fields = Form(dict(data_folder=str(self.root), **self.defaults), help_text=
                      "Use an empty directory or an existing MSDesign data root. "
                      "Allowances apply per submission including all candidates. Zero denies that action. "
                      "These settings remain on this PC.")
        box = W.QDialogButtonBox(W.QDialogButtonBox.Save | W.QDialogButtonBox.Cancel)
        box.accepted.connect(dialog.accept)
        box.rejected.connect(dialog.reject)
        W.QVBoxLayout(dialog).addWidget(panel(scrolled(fields),box))
        if dialog.exec():
            values = fields.read()
            root = Path(values.pop("data_folder"))
            if not root.is_absolute():
                raise ValueError("Specify an absolute data directory")
            self.root, self.defaults = root, values
            if self.w.settings:
                self.w.settings.setValue("programs", json.dumps(values))
                self.w.settings.setValue("dataRoot", str(root))
            self.history()

    def preview(self):
        rec = self.snapshot()
        study = projects.inputs(rec)[2]
        self.layers.preview(study)
        self.layer_dock.show()
        self.summary.setText(self.description(rec))

    def description(self, record):
        design, table, s, search = projects.inputs(record)
        population = len(s.source.rows) if s.source.shape == "table" else s.source.count
        details = [f"{record['active']}    /    {s.backend.upper()}    /    {s.action.title()}",
                   f"Electric: {s.electric}   •   Magnetic sources: {len(s.magnet)}   •   Gas: {s.gas.kind}",
                   f"Supplies: {len(table.channels) if table else 0}   •   Field probes: {len(s.points_m)}"]
        if s.action in ("trace","replay"):
            details.extend([f"Births: {population}   •   Window: {s.duration_s:g} s   •   Step limit: {s.max_step_s:g} s",
                            f"Aperture: {s.plane.name}   •   Radius: {s.plane.radius_m:g} m   •   Direction: {s.plane.direction:+}"])
        if search:
            details.append(f"{search.mode.title()}: {search.parameter}   /   {search.direction} {search.metric}")
        if s.backend != "reference":
            details.append(f"Local cores: {self.defaults['cores']}   •   Fly limit: {self.defaults['fly_limit']}   "
                           f"•   Solve limit: {self.defaults['solve_limit']}   "
                           f"•   Exploration per action: {self.defaults['exploration_mib']} MiB")
        elif s.electric in ("uniform", "map") and s.action != "voltages":
            details.append("Prescribed field. Electrode voltages do not generate this field. Supported walls absorb.")
        return "\n".join(details)

    def run(self):
        rec = self.snapshot()
        info = jobs.preview(rec, self.defaults)
        text = self.description(rec) + f"\nData: {self.root}\nRequest: {info['key'][:16]}"
        self.summary.setText(text)
        if W.QMessageBox.question(self.w, "Submit or reopen matching result?", text,
                                 W.QMessageBox.Yes | W.QMessageBox.Cancel, W.QMessageBox.Cancel) == W.QMessageBox.Yes:
            folder, _ = jobs.start(self.root, rec, self.defaults)
            self.history(folder)

    def history(self, select=None):
        select = select or self.queue.currentData()
        with C.QSignalBlocker(self.queue):
            self.queue.clear()
            for folder in jobs.folders(self.root):
                self.queue.addItem(folder.name, str(folder))
            self.queue.setCurrentIndex(max(0, self.queue.findData(str(select))))
        self.inspect()
        self.monitor.show()

    def selected(self):
        path = self.queue.currentData()
        if not path:
            raise ValueError("Select a job first")
        return Path(path)

    def inspect(self):
        folder = self.queue.currentData()
        if not folder:
            self.info.setText(f"No submissions in {self.root}")
            self.timer.stop()
            self.activity.setText("Jobs")
            return
        try:
            state = jobs.status(folder)
            name = state["state"]
            count = state.get("completed", 0)
            self.activity.setText(f"Jobs  ·  {name.title()}")
            self.info.setText(f"{state.get('label','')}   /   {state.get('backend','')}   /   {state.get('mode','')}"
                              f"    •    {name}    •    {count} complete    {state.get('message','')}")
            if name in ("running", "queued"):
                self.timer.start()
            else:
                self.timer.stop()
        except (ValueError, OSError) as exc:
            self.info.setText(str(exc))

    def open_inputs(self):
        if self.w.confirm():
            self.reset(jobs.snapshot(self.selected()))

    def open_report(self):
        path, _ = W.QFileDialog.getOpenFileName(self.w, "Open a detached report", "", "MSDesign report (*.h5)")
        if path:
            self.show(report=Path(path))

    def show(self, compare=False, *, report=None):
        if report:
            folder, rec = report, None
            data, label = jobs.detached_report(report), f"File / {report.parent.name} / {report.name}"
        else:
            folder = self.selected()
            rec = jobs.snapshot(folder)
            data = jobs.result(folder)
            label = f"{rec['active']} / {folder.name}"
        if compare:
            self.results.compare(data, label)
            self.spectra.compare(data, label)
            self.detection.compare(data, label)
        else:
            self.layers.clear()
            self.displayed = folder
            self.results.set_result(data, label)
            self.spectra.set_result(data)
            self.detection.set_result(data)
            self.tip.setText("Analysis: " + label)
            if report:
                self.tip.setText("Detached report. No matching model or permission to execute is assumed.")
            elif projects.matches(self.snapshot(), rec) and not data.get("candidates"):
                self.layers.set_result(data, projects.inputs(rec)[2], label)
            else:
                self.tip.setText("Showing a saved result. Open matching inputs to view 3D layers.")
        self.nav.setCurrentIndex(8)
        self.monitor.hide()

    def stop(self):
        folder = self.selected()
        if W.QMessageBox.question(self.w, "Request stop", "Stop between candidates? The active calculation will finish.") == W.QMessageBox.Yes:
            jobs.stop(folder)
            self.inspect()

    def resume(self):
        record = jobs.snapshot(self.selected())
        if W.QMessageBox.question(self.w, "Continue a stopped study", self.description(record)) == W.QMessageBox.Yes:
            folder, _ = jobs.start(self.root, record, self.defaults, resume=True)
            self.history(folder)

    def apply(self):
        folder = self.selected()
        result = jobs.result(folder, only=("candidates","search_parameters"))
        rows = result.get("candidates", ())
        if not rows:
            raise ValueError("Choose a completed parameter study")
        items = [f"{i+1}    {row['values']}    {row['metrics']}" for i,row in enumerate(rows)]
        axes = ", ".join(result["search_parameters"])
        item, ok = W.QInputDialog.getItem(self.w, "Load candidate as a new draft", axes, items, editable=False)
        if ok and self.w.confirm():
            d,v,s,search = projects.inputs(jobs.snapshot(folder))
            d,v,s = proposal(d,v,s,search,rows[items.index(item)]["values"])
            self.reset(projects.project(d, {"Candidate":projects.condition(v,s)}, "Candidate"))
            self.edited()
