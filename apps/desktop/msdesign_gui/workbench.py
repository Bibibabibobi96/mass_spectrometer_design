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
from .editors import axis_display, button, panel, scaled
from .layers import Layers
from .maintenance import DataManagement
from .signals import DetectionPanel, SpectraPanel


PAGES = ("Geometry", "Electrical", "Fields", "Particles", "Interactions", "Detection",
         "Simulation", "Sweeps && Optimization", "Analysis")
PROJECT = "MSDesign project (*.msproj.json)"


class Workspaces(W.QTabBar):
    """Mark the three families without adding a second level of navigation."""
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = G.QPainter(self)
        for i in range(self.count()):
            tab = self.tabRect(i)
            painter.fillRect(tab.x()+2, tab.bottom()-2, tab.width()-7, 3,
                             G.QColor(("#10a696", "#dc9239", "#628bdf")[i//3]))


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
        self.layers = Layers(w.scene, lambda: w.doc.design)
        self.layers.picked.connect(self.results.select_particle)
        self.results.picked.connect(self.layers.select_particle)
        self.layer_dock = self.dock("Layers", panel(self.layers.tools, scrolled(self.layers.controls)), C.Qt.LeftDockWidgetArea)
        self.layer_dock.setMinimumWidth(260)
        self.condition = W.QComboBox()
        self.condition.setMinimumWidth(143)
        self.condition.setMaximumWidth(260)
        self.condition.activated.connect(lambda: self.guard(self.change))
        self.nav = Workspaces()
        self.nav.setObjectName("pages")
        self.nav.setDrawBase(False)
        for name in PAGES:
            index = self.nav.addTab(name)
            family = ("Instrument & fields", "Beam & detection", "Research & results")[index//3]
            self.nav.setTabToolTip(index, family + " / " + name.replace("&&", "&"))
        self.nav.currentChanged.connect(self.switch)
        self.summary = note("")
        self.summary.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.summary.setAlignment(C.Qt.AlignTop)
        self.summary.setMargin(10)
        self.tip = note("")
        self.queue = W.QComboBox()
        self.queue.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.queue.setMinimumContentsLength(18)
        self.queue.currentIndexChanged.connect(self.inspect)
        self.info = note("")
        self.info.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.monitor = self.dock("Jobs", scrolled(panel(
            [self.queue, self.action("Refresh", self.history), self.action("Open inputs", self.open_inputs),
             self.action("Folder", lambda: G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.selected()))))],
            self.info, [self.action("Open result", self.show), self.action("Compare", lambda: self.show(True)),
                        self.action("Apply candidate…", self.apply), self.action("Open report file…", self.open_report),
                        None, self.action("Stop…", self.stop),
                        self.action("Continue…", self.resume)])), C.Qt.BottomDockWidgetArea)
        self.monitor.setMinimumHeight(155)
        self.timer = C.QTimer(self, interval=1200)
        self.timer.timeout.connect(self.inspect)
        run = self.action("Review run…", self.run)
        run.setObjectName("primary")
        self.overview = panel(self.tip, scrolled(self.summary), [self.action("Preview inputs", self.preview),
                              self.action("Show layers", self.show_layers), None, run])
        self.analysis = tabs(("Results", self.results), ("Spectra", self.spectra))
        for item in (self.overview, self.detection, self.analysis):
            w.lower.addWidget(item)
        f.magnets.layout().addWidget(self.action("Export magnetic map…", self.export_magnet))
        f.probes.layout().addRow(self.action("Generate vacuum grid…", self.probe_grid))
        self.editors = {2:f.fields, 3:panel(self.action("Emission / EI…", self.emission), scrolled(f.source)),
                        4:scrolled(f.interactions), 6:f.sim,
                        7:panel(f.enable, scrolled(f.search))}
        for item in self.editors.values():
            w.side.addWidget(item)
        self.currents = scrolled(f.magnets.currents)
        w.side.addWidget(self.currents)
        self.current_button = self.action("Coil / wire currents", self.show_currents)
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
        from .exchange import exchange
        project = W.QPushButton("Project")
        actions = W.QMenu(project)
        project.setMenu(actions)
        w.menuBar().addMenu(actions)
        actions.setTitle("&Project")
        for label, call in (("Open project…", self.open), ("Save project…", self.save),
                            ("Exchange files…", lambda: exchange(self)),
                            ("Save revision…", self.remember), ("Restore revision…", self.recall),
                            ("Rename condition…", self.rename), ("Remove condition…", self.remove),
                            ("Quick start", self.help)):
            actions.addAction(label).triggered.connect(lambda _, op=call: self.guard(op))
        tools = w.menuBar().addMenu("&Tools")
        tools.addAction("Research examples").setMenu(menu)
        tools.addAction("Jobs").triggered.connect(lambda: self.guard(self.history))
        tools.addAction("Data management…").triggered.connect(lambda: self.guard(lambda: DataManagement(w, self.root).exec()))
        tools.addAction("Local settings…").triggered.connect(lambda: self.guard(self.configure))
        help_menu = w.menuBar().addMenu("&Help")
        help_menu.addAction("Quick start", self.help, G.QKeySequence.HelpContents)
        if w.bundled:
            guide = Path(sys.executable).parent/"README.md"
            help_menu.addAction("User guide").triggered.connect(lambda: self.guide(guide))
        controls = [project, examples,
                    None, W.QLabel("Condition"), self.condition, self.action("Duplicate…", self.duplicate),
                    self.current_button, None, self.action("Layers", self.show_layers),
                    self.activity, self.action("Data", lambda: DataManagement(w, self.root).exec()),
                    self.action("Settings…", self.configure)]
        center = w.takeCentralWidget()
        header = scrolled(panel(controls))
        w.setCentralWidget(panel(header, self.nav, center))
        header.setFixedHeight(56)
        header.setVerticalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff)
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
        w.inspector.setVisible(page not in (5, 8))
        if page < 2:
            w.views.setCurrentIndex(page)
            w.switch_page(page)
            if page == 1 and not w.doc.design and not self.current_button.isHidden():
                self.show_currents()
        else:
            w.timebar.hide()
            if page in self.editors:
                w.side.setCurrentWidget(self.editors[page])
                self.guard(self.refresh_choices)
            w.lower.setCurrentWidget({5:self.detection, 8:self.analysis}.get(page, self.overview))
            if page in (5, 8):
                w.split.setSizes([245, 510])

    def show_layers(self):
        dock = self.layer_dock
        dock.show()
        dock.raise_()
        if not dock.isFloating() and self.w.dockWidgetArea(dock) == C.Qt.LeftDockWidgetArea:
            self.w.resizeDocks([dock], [max(dock.height(), self.w.height() // 2)], C.Qt.Vertical)

    def show_currents(self):
        self.w.side.setCurrentWidget(self.currents)
        self.w.timebar.hide()
        self.w.lower.setCurrentWidget(self.overview)
        self.guard(self.refresh_choices)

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

    def probe_grid(self):
        from msdesign.application.magnetics import magnetic_points
        grid = self.forms.probes.input_group("Replace probes with a uniform vacuum grid", dict(
            bounds_m=[[-.002,-.002,-.007],[.002,.002,.009]], shape=[9,9,33]))
        if grid:
            sources = self.forms.magnets.read() if self.forms.solve.controls["action"].currentText()=="magnetostatic" else ()
            points = magnetic_points(**grid, sources=sources)
            self.forms.set_lab_probes(points.tolist())
            self.edited()

    def export_magnet(self):
        from msdesign.application.magnetics import save_magnetic_map, save_solved_map
        study = self.forms.study(self.detection.settings())
        if study.action == "magnetostatic":
            if not self.displayed or not self.displayed.is_dir() or not projects.matches(
                    self.snapshot(), jobs.snapshot(self.displayed)):
                raise ValueError("Open the matching completed magnetic job and its inputs first")
            data = self.results.result
            path, _ = W.QFileDialog.getSaveFileName(self.w, "Save solved vacuum grid", "", "HDF5 (*.h5)")
            if path:
                info = save_solved_map(path, data["points_m"], data["magnetic_t"][0],
                                       sources=study.magnet, basis="COMSOL magnetostatics/" + self.displayed.name)
                W.QMessageBox.information(self.w, "Map saved", f"{info['path']}\nFrame: {info['frame']}\n"
                                          f"Basis: {info['basis']}\nUse as a map instead of the solved sources.")
            return
        bounds = study.resolved(self.w.doc.design).bounds_m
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

    def guide(self, guide):
        dialog = W.QDialog(self.w)
        dialog.setWindowTitle("MSDesign guide")
        area = W.QTextBrowser()
        area.setMarkdown(guide.read_text(encoding="utf-8"))
        W.QVBoxLayout(dialog).addWidget(area)
        dialog.resize(800, 620)
        dialog.exec()

    def help(self):
        W.QMessageBox.information(self.w, "Research workflow",
            "Start with a Research example or use File to build a model. All research inputs use SI unless labelled.\n\n"
            "Instrument & fields   •   Select a part in Model. Use Geometry for shape, Electrical for wiring and drives, "
            "Fields for applied sources and gas.\n\nBeam & detection   •   Enter births, collisions and detector response. "
            "Skip these for field-only calculations.\n\nResearch & results   •   Check the method and probes in Simulation. "
            "Enable Sweeps & Optimization only for a study. Review run submits a snapshot. Check Jobs for results.\n\n"
            "Save project includes all conditions and named revisions. Save model exports the instrument only. "
            "Use Project → Exchange files for another PC. Set local programs and the data folder in Settings.")

    def remember(self):
        name, ok = W.QInputDialog.getText(self.w, "Save revision in project", "Revision name")
        if ok:
            self.revisions = projects.remember(self.snapshot(), name.strip())["revisions"]
            self.dirty = True
            self.w.title()

    def recall(self):
        if not self.revisions:
            raise ValueError("No revisions yet. Save a named revision first.")
        name, ok = W.QInputDialog.getItem(self.w, "Restore revision", "Replace current inputs with",
                                          list(self.revisions), editable=False)
        if ok and self.w.confirm():
            self.reset(projects.recall(self.snapshot(), name), self.path)
            self.edited()

    def rename(self):
        name, ok = W.QInputDialog.getText(self.w, "Rename condition", "New name", text=self.active)
        if ok and name.strip() != self.active:
            self.snapshot()
            name = name.strip()
            if not name or name in self.named:
                raise ValueError("Choose a unique nonempty name")
            self.named[name] = self.named.pop(self.active)
            self.active = name
            self.condition.setItemText(self.condition.currentIndex(), name)
            self.edited()

    def remove(self):
        record = self.snapshot()
        if len(self.named) < 2:
            raise ValueError("Keep at least one condition")
        if W.QMessageBox.question(self.w, "Remove condition", f"Remove {self.active} from this project?",
                                  W.QMessageBox.Yes | W.QMessageBox.Cancel, W.QMessageBox.Cancel) == W.QMessageBox.Yes:
            del record["conditions"][self.active]
            self.reset(dict(record, active=next(iter(record["conditions"]))), self.path)
            self.edited()

    def snapshot(self):
        if not self.w.drafts():
            raise ValueError("Finish the current edit")
        f = self.forms
        inputs = projects.condition(self.drives(), f.study(self.detection.settings()),
                                    Search(**f.search.read()) if f.enable.isChecked() else None)
        self.named[self.active] = inputs
        return dict(projects.project(self.w.doc.design, self.named.copy(), self.active),
                    spectra=self.spectra.settings(), revisions=self.revisions)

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
            self.forms.fields.setCurrentIndex(int(bool(study.magnet)))
            self.detection.set_settings(study.analysis)
            self.spectra.set_settings(record.get("spectra", {}))
            self.active = record["active"]
            self.named = record["conditions"].copy()
            self.revisions = record.get("revisions", {})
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
        self.snapshot()
        if not name or name in self.named:
            raise ValueError("Choose a unique nonempty name")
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
        self.show_layers()
        self.summary.setText(self.description(rec))

    def description(self, record):
        design, table, s, search = projects.inputs(record)
        emitter = s.bindings.get("emission")
        s = s.resolved(design)
        population = len(s.source.rows) if s.source.shape == "table" else s.source.count
        details = [f"{record['active']}    /    {s.backend.upper()}    /    {s.action.title()}",
                   f"Electric: {s.electric}   •   Magnetic sources: {len(s.magnet)}   •   Gas: {s.gas.kind}",
                   f"Supplies: {len(table.channels) if table else 0}   •   Field probes: {len(s.points_m)}"]
        if s.action == "geometry":
            details[1:] = ["Installed dimensions and clearances only. No field or particle calculation."]
        if s.action == "magnetostatic":
            details[1:] = [f"Lab Z • {len(s.magnet)} magnetic sources • mesh {s.mesh_level} • {len(s.points_m)} vacuum probes",
                           "Magnetic sources only. No electrode field, gas, particle motion or detector."]
        if s.action in ("trace","replay"):
            face = s.plane
            size = (f"Full size {2*face.half_widths_m[0]:g} × {2*face.half_widths_m[1]:g} m, width along {face.width_axis}"
                    if face.half_widths_m else f"Radii {face.inner_radius_m:g} to {face.radius_m:g} m")
            details.extend([f"Births: {population}   •   Window: {s.duration_s:g} s   •   Step limit: {s.max_step_s:g} s",
                            f"Aperture: {face.name}   •   {size}   •   Direction: {face.direction:+}"])
            details.append(f"Lab center (m): {tuple(map(float, s.plane.center_m))}   Normal: {tuple(map(float, s.plane.normal))}")
            if emitter:
                details.append(f"Births follow {emitter} at each candidate geometry.")
            elif s.source.origin:
                details.append("Recorded births stay fixed in laboratory coordinates.")
        if s.gas.kind in ("linear", "step") and s.action not in ("voltages", "magnetostatic", "geometry"):
            axis = s.gas.axis if isinstance(s.gas.axis, str) else tuple(map(float, s.gas.axis))
            details.append(f"Gas axis: {axis}   Lab knots (m): {tuple(map(float, s.gas.knots_m))}")
        if search:
            from msdesign.application.studies import axes, units
            variables = axes(search)
            quantities = units(design, table, s)
            details.append(f"{search.mode.title()} · {len(variables)} variables · limit {search.limit}")
            if s.action in ("trace", "replay"):
                details.append("Aperture changes allowed. Compare window sizes." if search.vary_aperture else
                               "Candidate windows must match the baseline aperture size.")
            for axis in variables:
                spec = axis['values'] if search.mode == 'sweep' else (axis['lower'], axis['upper'])
                key, factor = axis_display(axis['parameter'], quantities)
                details.append(f"{key}   {tuple(scaled(x, factor) for x in spec)}")
            details.append("Goals: " + ", ".join([f"{search.direction} {search.metric}"] +
                           [f"{o['direction']} {o['metric']}" for o in search.objectives]))
        if s.backend != "reference":
            details.append(f"Local cores: {self.defaults['cores']}   •   Fly limit: {self.defaults['fly_limit']}   "
                           f"•   Solve limit: {self.defaults['solve_limit']}   "
                           f"•   Exploration per action: {self.defaults['exploration_mib']} MiB")
        elif s.electric in ("uniform", "map") and s.action not in ("voltages", "geometry"):
            details.append("Prescribed field. Electrode voltages do not generate this field. Supported walls absorb.")
        if s.action in ("trace", "replay", "field") and any(m["kind"] == "uniform" for m in s.magnet):
            details.append("Uniform B extends beyond sector windows. Finite pole edges and their losses are omitted.")
        return "\n".join(details)

    def run(self):
        rec = self.snapshot()
        info, prior = jobs.review(self.root, rec, self.defaults)
        text = self.description(rec) + f"\nData: {self.root}\nRequest: {info['key'][:16]}"
        existing = self.root/"jobs"/info["key"][:16]
        if prior == existing:
            text += "\nMatching submission: " + jobs.status(existing)["state"] + ". No new calculation."
        elif prior:
            if "solution_key" in info:
                text += f"\nRead magnetic solution from {prior.name}. No new solve."
            else:
                use = W.QMessageBox.question(self.w, "Reuse recorded motion?",
                    f"Job {prior.name} has the same motion inputs. Open it for Detection → Build from crossings? "
                    "Choose No only to submit a separate calculation.",
                    W.QMessageBox.Yes | W.QMessageBox.No | W.QMessageBox.Cancel, W.QMessageBox.Yes)
                if use == W.QMessageBox.Yes:
                    self.history(prior)
                    self.show()
                    self.nav.setCurrentIndex(5)
                    return
                if use != W.QMessageBox.No:
                    return
        self.summary.setText(text)
        if W.QMessageBox.question(self.w, "Submit or reopen matching result?", text,
                                 W.QMessageBox.Yes | W.QMessageBox.Cancel, W.QMessageBox.Cancel) == W.QMessageBox.Yes:
            folder, _ = jobs.start(self.root, rec, self.defaults, reviewed=(info, prior))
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
            data = jobs.detached_report(report)
            label = "File / " + " / ".join(str(x) for x in (
                data.get("source_condition"), data.get("source_job"), report.name) if x)
        else:
            folder = self.selected()
            rec = jobs.snapshot(folder)
            data = jobs.result(folder)
            label = f"{rec['active']} / {folder.name}"
        if compare:
            self.results.compare(data, label)
            self.spectra.compare(data, label)
            self.detection.compare(data, label)
            if rec is not None and not data.get("candidates"):
                self.layers.overlay(data, projects.inputs(rec)[2], label, model=rec["design"])
                self.show_layers()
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
                self.layers.set_result(data, projects.inputs(rec)[2], label, model=rec["design"])
            elif data.get("retained_index") is not None:
                self.tip.setText(f"Detailed result for candidate {data['retained_index']+1} of {len(data['candidates'])}")
            else:
                self.tip.setText("Showing a saved result. Open matching inputs to view 3D layers.")
        self.nav.setCurrentIndex(8)
        self.analysis.setCurrentIndex(0)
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
        result = jobs.result(folder, only=("candidates","search_parameters","search_quantities","retained_index"))
        rows = result.get("candidates", ())
        if not rows:
            raise ValueError("Choose a completed parameter study")
        labels = [axis_display(key, result.get("search_quantities", {})) for key in result["search_parameters"]]
        items = []
        for i, row in enumerate(rows):
            values = tuple(scaled(x, factor) for x, (_, factor) in zip(row["values"], labels, strict=True))
            items.append(f"{i+1}    {values}    {row['metrics']}")
        axes = ", ".join(key for key, _ in labels)
        item, ok = W.QInputDialog.getItem(self.w, "Load candidate as a new draft", axes, items, current=result.get("retained_index") or 0, editable=False)
        if ok and self.w.confirm():
            d,v,s,search = projects.inputs(jobs.snapshot(folder))
            d,v,s = proposal(d,v,s,search,rows[items.index(item)]["values"])
            self.reset(projects.project(d, {"Candidate":projects.condition(v,s)}, "Candidate"))
            self.edited()
