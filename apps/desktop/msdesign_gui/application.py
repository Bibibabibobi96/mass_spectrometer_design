"""MSDesign Desktop. One editable revision, one installation and one absolute clock."""
import os
from pathlib import Path
import sys
import textwrap
import traceback

os.environ.setdefault("QT_API", "pyside6")
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np

from msdesign.adapters.cadquery.queries import bounds_m
from msdesign.adapters.cadquery.solids import source_members
from msdesign.adapters.cadquery.step import geometry_relations
from msdesign.assemblies.assembly import Alignment, Assembly, datums
from msdesign.components.magnetic_deflector.sector import MagneticSector
from msdesign.components.multipole import Multipole
from msdesign.geometry.electrodes import physical_name

from . import __version__
from .document import Document
from .workbench import Workbench
from .editors import Inputs, button, choice, form, numbers, panel, scaled
from .connections import Connections
from .traces import Lane, samples, table, voltage
from .electrical import Circuit, edit_supplies, wiring_dialog
from .examples import COMPONENTS, EXAMPLES, SHAPES, shape_example
from .export import deliver
from .files import bind_step, open_document, save_document, export_options, verified_paths
from .inspection import dimensions, filter_index, index_tree, input_changes, installation_changes
from .installation import boolean_part, change_mount, edit_bend, edit_side, new_mount, owner, step_part, terminals
from .viewport import Job, Viewport, meshes


class Change(G.QUndoCommand):
    def __init__(self, window, text, doc):
        super().__init__(text)
        self.window, self.before, self.after = window, window.doc, doc

    def undo(self):
        self.window.show_document(self.before)

    def redo(self):
        self.window.show_document(self.after)


def number(value, suffix):
    field = W.QDoubleSpinBox()
    field.setRange(-1e9, 1e9)
    field.setDecimals(6)
    field.setSingleStep(.1)
    field.setValue(value)
    field.setSuffix(suffix)
    field.setKeyboardTracking(False)
    return field


class Window(W.QMainWindow):
    def __init__(self, path=None, *, settings=None):
        super().__init__()
        self.doc, self.file, self.example = Document(None), None, ""
        self.stack = G.QUndoStack(self)
        self.stack.setUndoLimit(80)
        self.stack.cleanChanged.connect(self.title)
        self.queue = C.QThreadPool(self)
        self.queue.setMaxThreadCount(1)
        self.jobs, self.sources = set(), {}
        self.generation = 0
        self.selected, self.hidden, self.inputs, self.conflicts = set(), set(), set(), set()
        self.prepared, self.marker = None, None
        self.issue = self.error = ""
        self.settings = settings
        self.edit_path = self.path = ""
        self.setDockOptions(W.QMainWindow.AllowTabbedDocks | W.QMainWindow.AnimatedDocks)
        self.resize(1500, 900)
        self.setStyleSheet(STYLE)
        self.scope, self.grids = "", set()
        self.views = W.QTabBar()
        self.views.setObjectName("pages")
        self.views.setDrawBase(False)
        for label in ("Installation", "Wiring", "Waveforms"):
            self.views.addTab(label)
        self.counts = W.QLabel()
        self.counts.setObjectName("muted")
        self.scopes = W.QTabBar()
        self.scopes.setObjectName("scopes")
        self.scopes.setDrawBase(False)
        self.scopes.setExpanding(False)
        self.scopes.setElideMode(C.Qt.ElideMiddle)
        self.scopes.currentChanged.connect(lambda i: self.set_scope(self.scopes.tabData(i)) if i >= 0 else None)
        self.scopes.tabBarClicked.connect(self.reselect_scope)
        self.selection = choice([])
        self.selection.setMinimumContentsLength(12)
        self.selection.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.selection.activated.connect(self.select_member)
        self.back = button("Back to assembly", lambda: self.set_scope(""))
        self.clear = button("Clear selection", lambda: self.set_scope(self.scope))
        self.scope_title = W.QLabel()
        self.scope_title.setObjectName("heading")
        self.scope_title.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.counts.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.counts.setAlignment(C.Qt.AlignRight | C.Qt.AlignVCenter)
        self.scene = Viewport()
        self.scene.picked.connect(lambda k: self.focus({k}))
        self.scene.view.view_isometric()
        self.mode = choice(["Instance", "Metal", "Group", "Supply", "Potential"])
        self.mode.currentIndexChanged.connect(self.paint)
        self.limit = number(150., " V")
        self.limit.setMinimum(.000001)
        self.limit.valueChanged.connect(self.paint)
        self.legend = W.QLabel("Rotation with left drag   /   wheel to zoom")
        self.legend.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.opacity = W.QSlider(C.Qt.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(100)
        self.opacity.setMaximumWidth(110)
        self.opacity.valueChanged.connect(self.paint)
        self.wire = W.QCheckBox("Wire")
        self.frames = W.QCheckBox("Axes")
        self.clip = W.QCheckBox("Clip 3D")
        self.clip.toggled.connect(self.cut)
        for check in (self.wire, self.frames):
            check.toggled.connect(self.paint)
        self.pan = button("Pan", lambda checked: setattr(self.scene, "pan_mode", checked))
        self.pan.setCheckable(True)
        self.pan.setToolTip("Pan with left drag. Middle drag or Shift + left drag also works.")
        self.fit_button = button("Fit", lambda: self.scene.fit())
        self.model = button("Model", lambda: self.model_dock.setVisible(not self.model_dock.isVisible()))
        self.model.setCheckable(True)
        self.opacity.setToolTip("3D opacity")
        self.swatches = W.QLabel('<span style="color:#e9a43c">■</span> Selected &nbsp; '
                                 '<span style="color:#29bca9">■</span> Related')
        self.scene_box = panel([self.scope_title, self.mode, self.wire, self.frames, self.opacity,
                                self.pan, self.fit_button, button("Top", lambda: self.scene.fit(top=True))],
                               self.scene, [self.swatches, self.legend, self.limit])
        self.axis = choice(["X", "Y", "Z", "Guide station"])
        self.offset = number(0., " mm")
        self.station = choice([])
        self.station.setMaximumWidth(195)
        self.station.hide()
        self.section = FigureCanvasQTAgg(Figure(layout="constrained"))
        self.section.setMinimumHeight(150)
        self.axis.currentIndexChanged.connect(self.cut)
        self.offset.valueChanged.connect(self.cut)
        self.station.currentIndexChanged.connect(self.cut)
        self.positions = table(["Mount", "Mode", "X (mm)", "Y (mm)", "Z (mm)", "Gap (mm)", "Reference"])
        self.positions.itemClicked.connect(lambda r, _: self.set_scope(r.text(0)))
        self.mount_tabs = W.QTabWidget()
        self.mount_tabs.addTab(self.positions, "Installed positions")
        self.mount_tabs.addTab(panel([self.axis, self.station, self.offset, self.clip], self.section), "Section")
        self.mount_tabs.currentChanged.connect(self.plot)
        self.wave = FigureCanvasQTAgg(Figure(layout="constrained"))
        self.wave.setMinimumHeight(150)
        self.wave.mpl_connect("button_press_event", self.seek)
        self.start, self.end = number(0., " us"), number(4., " us")
        for field in (self.start, self.end):
            field.valueChanged.connect(self.plot)
        self.quantity = choice(["All signals", "Supplies", "Groups", "Difference"])
        self.quantity.currentIndexChanged.connect(self.plot)
        self.lanes = table(["Signal", "Time (µs)", "± Scale (V)", "Reading"])
        self.lanes.header().setStretchLastSection(False)
        self.lanes.header().setSectionResizeMode(0, W.QHeaderView.Interactive)
        self.lanes.header().setSectionResizeMode(1, W.QHeaderView.Stretch)
        self.lanes.setColumnWidth(0, 190)
        self.lanes.setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.lanes.itemClicked.connect(self.pick_lane)
        self.overlay = W.QCheckBox("Overlay")
        self.overlay.toggled.connect(self.plot)
        self.lane_rows = []
        self.wave_box = panel([self.quantity, self.start, self.end, self.overlay], self.lanes, self.wave)
        self.tree = W.QTreeWidget()
        self.toggled_item = None
        self.tree.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.header().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.itemClicked.connect(self.select_tree)
        self.tree.itemActivated.connect(self.locate)
        self.tree.setToolTip("Double-click a body to edit geometry. Choose Electrical for its wiring.")
        self.tree.itemChanged.connect(self.toggle)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Find by name")
        self.search.textChanged.connect(self.filter)
        self.perspective = choice(["Assembly", "Electrical", "Geometry"])
        self.index = W.QTreeWidget()
        self.index.setHeaderHidden(True)
        self.index.setIndentation(12)
        self.index.header().setStretchLastSection(False)
        self.index.header().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        self.index.itemClicked.connect(self.select_index)
        self.index.itemActivated.connect(self.locate_index)
        self.index.hide()
        self.perspective.currentIndexChanged.connect(self.reindex)
        self.model_dock = W.QDockWidget("Model", self)
        self.model_dock.setObjectName("Model")
        self.model_dock.setWidget(panel(self.perspective, self.search, self.tree, self.index,
                                  [button("Isolate", self.isolate), button("Show all", self.reveal)]))
        self.addDockWidget(C.Qt.LeftDockWidgetArea, self.model_dock)
        self.model_dock.visibilityChanged.connect(self.model.setChecked)
        self.model_dock.hide()
        self.editor = Inputs()
        self.caption = W.QLabel()
        self.caption.setWordWrap(True)
        self.shared = W.QCheckBox("Edit all linked uses")
        self.affected = W.QLabel()
        self.affected.setWordWrap(True)
        self.preview = W.QLabel()
        self.preview.setWordWrap(True)
        self.preview.setMaximumHeight(80)
        self.preview_timer = C.QTimer(self, singleShot=True, interval=200)
        self.preview_timer.timeout.connect(self.preview_inputs)
        self.shared.toggled.connect(lambda: self.preview_timer.start())
        self.editor.itemChanged.connect(lambda *_: self.preview_timer.start())
        apply = button("Apply", self.apply)
        apply.setObjectName("primary")
        self.placement = W.QLabel()
        self.placement.setWordWrap(True)
        self.placement.setObjectName("summary")
        self.move = button("Move / rotate…", lambda: self.mount("Move"))
        self.align = button("Align…", lambda: self.mount("Align"))
        self.freeze = button("Freeze", lambda: self.mount("Freeze"))
        self.caption.setObjectName("heading")
        self.properties = panel(self.caption, self.placement, [self.move, self.align, self.freeze],
                                self.editor, self.shared, self.affected, self.preview,
                                [button("Revert", self.reset_editor), apply])
        self.circuit = Circuit()
        self.circuit.selected.connect(self.focus)
        self.circuit.edit.connect(self.supply)
        self.cursor = number(0., " us")
        self.cursor.valueChanged.connect(self.tick)
        self.slider = W.QSlider(C.Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self.scrub)
        self.connections = Connections(self)
        self.lower = W.QStackedWidget()
        for widget in (self.mount_tabs, self.connections.diagram, self.wave_box):
            self.lower.addWidget(widget)
        self.timebar = panel([W.QLabel("Experiment time"), self.cursor, self.slider])
        self.split = W.QSplitter(C.Qt.Vertical)
        self.split.addWidget(self.scene_box)
        from .conditions import scrolled
        bottom = scrolled(panel(self.timebar, self.lower))
        bottom.setMinimumHeight(170)
        bottom.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Ignored)
        self.split.addWidget(bottom)
        self.split.setChildrenCollapsible(False)
        self.side = W.QStackedWidget()
        self.side.addWidget(self.properties)
        self.side.addWidget(self.connections)
        self.side.setMinimumWidth(338)
        self.columns = W.QSplitter()
        self.columns.addWidget(self.split)
        self.inspector = scrolled(self.side)
        self.inspector.setMinimumWidth(306)
        self.columns.addWidget(self.inspector)
        self.columns.setChildrenCollapsible(False)
        self.columns.setStretchFactor(0, 1)
        self.columns.setStretchFactor(1, 0)
        self.setCentralWidget(panel([self.views, self.counts],
                                    [self.model, W.QLabel("Scope"), self.scopes, None, self.selection, self.clear, self.back],
                                    self.columns))
        self.views.currentChanged.connect(self.switch_page)
        self.state = W.QLabel()
        self.state.setObjectName("state")
        self.statusBar().addPermanentWidget(self.state)
        self.actions()
        self.desk = Workbench(self)
        self.dark.setChecked(True)
        self.reset_layout()
        if settings is not None:
            if settings.contains("layout"):
                self.restoreState(settings.value("layout"))
                self.restoreGeometry(settings.value("geometry"))
                self.columns.restoreState(settings.value("columns"))
                self.split.restoreState(settings.value("split"))
            self.dark.setChecked(settings.value("dark", True, bool))
            self.recent_files()
        if path:
            self.load(Document(None), None)
            C.QTimer.singleShot(0, lambda: self.desk.guard(lambda: self.desk.open(path))
                                if path.name.endswith(".msproj.json") else self.open_file(path))
        elif self.bundled:
            self.load(Document(None), None)
            self.desk.example("R01 Axial plate gap and replay")
        else:
            self.new(EXAMPLES["Tandem quadrupoles"](), "Tandem quadrupoles")

    def reset_layout(self):
        self.model_dock.hide()
        self.columns.setSizes([1060, 397])
        self.split.setSizes([375, 370])

    def actions(self):
        bar = self.addToolBar("Design")
        bar.setObjectName("Design")
        bar.setMovable(False)
        mark = W.QLabel("  MSDesign    ")
        mark.setObjectName("brand")
        bar.addWidget(mark)
        self.bundled = getattr(sys, "frozen", False) and (Path(sys.executable).parent / "Examples").is_dir()
        bar.addSeparator()

        def action(menu, title, call, key="", tool=False):
            a = menu.addAction(title)
            a.triggered.connect(lambda: call())
            if key:
                a.setShortcut(G.QKeySequence(key))
            if tool:
                bar.addAction(a)
            return a

        file = self.menuBar().addMenu("&File")
        action(file, "New", lambda: self.new(Document(None)), "Ctrl+N", True)
        action(file, "Open model...", self.open_file, "", True)
        action(file, "Open project...", lambda: self.desk.guard(self.desk.open), "Ctrl+O")
        self.recent = file.addMenu("Recent models")
        self.recent.setEnabled(False)
        examples = file.addMenu("Examples")
        for title, factory in EXAMPLES.items():
            action(examples, title, lambda f=factory, n=title: self.new(f(), n))
        action(file, "Save model as...", self.save, "", True)
        action(file, "Save project...", lambda: self.desk.guard(self.desk.save), "Ctrl+S")
        action(file, "Save design without drives...", lambda: self.save("design"))
        action(file, "Save geometry only...", lambda: self.save("geometry"))
        action(file, "Save selected design...", self.extract)
        action(file, "Compare inputs...", self.compare)
        output = file.addMenu("Export")
        for label in ("STEP", "SIMION", "SIMION + STL", "COMSOL"):
            action(output, label+"...", lambda k=label: self.export(k))
        action(file, "Close", self.close, "Ctrl+Q")
        edit = self.menuBar().addMenu("&Edit")
        bar.addSeparator()
        for label, key, callback, enabled in (("Undo", "Ctrl+Z", self.stack.undo, self.stack.canUndoChanged),
                                               ("Redo", "Ctrl+Y", self.stack.redo, self.stack.canRedoChanged)):
            a = action(edit, label, lambda f=callback: self.drafts() and f(), key, True)
            a.setEnabled(False)
            enabled.connect(a.setEnabled)
        add = self.menuBar().addMenu("&Insert")
        for group, items, make in [("Component", COMPONENTS, lambda n: COMPONENTS[n]()),
                                   ("Free shape", SHAPES, shape_example)]:
            menu = add.addMenu(group)
            for name in items:
                action(menu, name, lambda n=name, f=make: self.insert(f(n)))
        action(add, "Design from file...", self.insert_file)
        action(edit, "Replace from file...", lambda: self.insert_file(replacing=True))
        action(add, "External STEP member...", lambda: self.external(True))
        action(add, "Reconnect STEP source...", lambda: self.external(False))
        install = self.menuBar().addMenu("&Assembly")
        for op in ("Move", "Align", "Freeze", "Linked copy", "Independent copy", "Detach", "Rename", "Remove"):
            action(install, op, lambda s=op: self.mount(s))
        action(edit, "Boolean tool...", lambda: self.special(boolean_part))
        action(edit, "Free part connections...", lambda: self.special(terminals))
        action(edit, "Edit one mirror...", lambda: self.special(edit_side))
        action(edit, "Circular bend and banks...", lambda: self.special(edit_bend))
        action(edit, "Edit supplies...", self.supply)
        action(edit, "Assembly wiring...", self.connect_supply)
        bar.addSeparator()
        for title, menu in (("+ Insert", add), ("Assembly", install), ("Export", output)):
            b = W.QToolButton()
            b.setText(title)
            b.setMenu(menu)
            b.setPopupMode(W.QToolButton.InstantPopup)
            bar.addWidget(b)
        check = self.menuBar().addMenu("&Inspect")
        action(check, "Measure selection", lambda: self.check(True), "", True)
        action(check, "Points and datum planes...", self.measure_frames)
        action(check, "Resolved dimensions...", self.show_dimensions)
        action(check, "External STEP dependencies...", self.dependencies)
        action(check, "Check design", lambda: self.check(False), "F6", True)
        view = self.menuBar().addMenu("&View")
        for d in self.findChildren(W.QDockWidget):
            view.addAction(d.toggleViewAction())
        action(view, "Reset layout", self.reset_layout)
        self.dark = view.addAction("Dark theme")
        self.dark.setCheckable(True)
        self.dark.toggled.connect(self.theme)
        self.layers = {}
        for label in ("Ideal grids", "Design curves", "Body names"):
            item = view.addAction(label)
            item.setCheckable(True)
            item.setChecked(label == "Ideal grids")
            item.toggled.connect(self.layers_changed)
            self.layers[label] = item
        for s in ("isometric", "xy", "xz", "yz"):
            action(view, s.upper(), getattr(self.scene.view, "view_"+s))
        action(view, "Fit", self.scene.fit, "F")
        action(view, "Look along selected +Z", self.local_view)
        if self.settings is not None:
            action(view, "Remember camera", self.remember_camera)
            action(view, "Restore camera", self.restore_camera)
        action(view, "Clear 3D clip", lambda: self.clip.setChecked(False))
        action(view, "Save white-background view...", self.save_view)

    def recent_files(self, path=None):
        if self.settings is None:
            return
        items = self.settings.value("recent", [], list)
        if path:
            items = [str(path.absolute()), *(p for p in items if p != str(path.absolute()))][:8]
            self.settings.setValue("recent", items)
        self.recent.clear()
        self.recent.setEnabled(bool(items))
        for item in items:
            self.recent.addAction(item).triggered.connect(lambda _, p=item: self.open_file(Path(p)))

    def theme(self, dark):
        self.setStyleSheet(STYLE + (DARK if dark else ""))
        self.scene.view.set_background("#10202d" if dark else "#dce6ee", top="#142837" if dark else "#f8fafc")
        self.scene.view.render()

    def save_view(self):
        path = W.QFileDialog.getSaveFileName(self, "New engineering view", "", "PNG (*.png)")[0]
        if not path:
            return
        with Path(path).open("xb") as f:
            if self.views.currentIndex() == 2 or (not self.views.currentIndex() and self.mount_tabs.currentIndex()):
                canvas = self.wave if self.views.currentIndex() == 2 else self.section
                if canvas is self.wave and self.lanes.isVisible():
                    self.draw_overlay()
                canvas.figure.savefig(f, format="png", facecolor="white", dpi=180)
            else:
                from PIL import Image
                try:
                    self.scene.view.set_background("white")
                    self.scene.view.render()
                    Image.fromarray(self.scene.view.screenshot(return_img=True)).save(f, "PNG")
                finally:
                    self.theme(self.dark.isChecked())

    def remember_camera(self):
        camera = self.scene.view.camera
        self.settings.setValue("camera", [*camera.position, *camera.focal_point, *camera.up, camera.parallel_scale])
        self.statusBar().showMessage("Camera saved on this computer", 3000)

    def restore_camera(self):
        camera = np.asarray(self.settings.value("camera", [], list), dtype=float)
        if camera.shape != (10,) or not np.isfinite(camera).all() or camera[-1] <= 0:
            raise ValueError("Use Remember camera first")
        view = self.scene.view
        view.camera_position = camera[:9].reshape(3, 3).tolist()
        view.camera.parallel_scale = camera[-1]
        view.reset_camera_clipping_range()
        view.render()

    def local_view(self):
        pose = self.doc.assembly.extract(self.path, installed=True).placement if self.path else None
        if pose is None:
            raise ValueError("Select an installed instance")
        self.scene.view.view_vector(-pose.rotation[:, 2], viewup=pose.rotation[:, 1])

    def layers_changed(self):
        if self.scene.ready:
            self.scene.layers(self.invisible(), *(self.layers[k].isChecked() for k in
                              ("Design curves", "Body names", "Ideal grids")))
            self.paint()
            if not self.views.currentIndex():
                self.plot()

    def station_pose(self):
        if self.axis.currentIndex() == 3:
            if not self.station.count():
                raise ValueError("Install a guide to inspect its local sections")
            part, pose = self.doc.assembly.instances[self.station.currentText()]
            frame, _ = part.section(scaled(self.offset.value(), .001))
            return pose.compose(frame)

    def cut(self):
        self.station.setVisible(self.axis.currentIndex() == 3)
        if self.scene.ready:
            plane = None
            if self.clip.isChecked():
                try:
                    pose = self.station_pose()
                    if pose is None:
                        normal = np.eye(3)[self.axis.currentIndex()]
                        plane = normal*scaled(self.offset.value(), .001), normal
                    else:
                        plane = pose.translation_m, pose.rotation[:, 2]
                except ValueError as exc:
                    self.statusBar().showMessage(str(exc))
            self.scene.set_cut(plane)
        if not self.views.currentIndex():
            self.plot()

    def reindex(self):
        alternate = bool(self.perspective.currentIndex())
        self.tree.setVisible(not alternate)
        self.index.setVisible(alternate)
        index_tree(self.index, self.perspective.currentText(), self.doc, self.circuit)
        self.filter()

    def locate_index(self, item, column):
        if item.data(0, C.Qt.UserRole):
            self.select_index(item, column)
            self.desk.nav.setCurrentIndex(int(bool(self.inputs)))

    def select_index(self, item, _):
        entry = item.data(0, C.Qt.UserRole)
        if entry:
            self.focus(*entry)
            title = item.parent().text(0)
            if title == "Design curves":
                self.layers[title].setChecked(True)
            elif title == "Reference frames":
                self.frames.setChecked(True)

    def preview_inputs(self):
        if not self.doc.design:
            self.preview.clear()
            return
        self.affected.setText(self.edit_hint)
        self.affected.setToolTip(self.edit_hint)
        try:
            edited = self.editor.changed()
            doc = self.doc.replace_part(self.edit_path, self.editor.candidate(),
                                        shared=self.shared.isChecked()) if edited else self.doc
            rows = list(dimensions(doc.assembly, self.path))
            if edited:
                changes = list(installation_changes(self.doc.assembly, doc.assembly))
                if changes:
                    self.affected.setText(" · ".join(changes[:3]) +
                                           (f" (+{len(changes)-3})" if len(changes)>3 else ""))
                    self.affected.setToolTip("\n".join(changes))
            rows.sort(key=lambda s: "XYZ" in s)
            title = "Draft" if edited else "Resolved"
            self.editor.show_installed(rows, title)
            self.preview.setText(title + "   /   " + "\n".join(rows[:2]) if rows else "")
            self.preview.setToolTip("\n".join(rows))
        except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError, IndexError) as exc:
            self.editor.show_installed((), "")
            self.preview.setText("Check draft   /   " + str(exc))
            self.preview.setToolTip(str(exc))

    def show_dimensions(self):
        self.report("Resolved dimensions and installed frames", "\n".join(dimensions(self.doc.assembly, ""))
                    or "No design dimensions available")

    def title(self):
        label = self.desk.path.name if self.desk.path else self.file.name if self.file else self.example or "Untitled"
        clean = self.stack.isClean() and not self.desk.dirty
        self.setWindowTitle(f"{label}{'' if clean else ' *'}   |   MSDesign Desktop   v{__version__}")

    def submit(self, work, done):
        job = Job(work, done)
        self.jobs.add(job)
        job.finished.connect(self.finished, C.Qt.QueuedConnection)
        self.queue.start(job.run)
        self.status()

    def finished(self, job, result, error):
        self.jobs.remove(job)
        job.done(result, error)
        self.status()

    def status(self):
        self.state.setText("  Processing...  " if self.jobs else f"  {len(self.scene.solids)} solids    /    "
                           f"{len(self.circuit.keys)} supplies  ")
        message = self.error or self.issue
        self.statusBar().showMessage(message)
        self.statusBar().setToolTip(message)

    def load(self, doc, path):
        self.example = ""
        self.file = path
        self.recent_files(path)
        self.stack.clear()
        self.path = next(iter(doc.assembly.instances), "") if doc.design is not None else ""
        self.scope = ""
        self.connections.active = None
        self.hidden.clear()
        self.selected.clear()
        self.inputs.clear()
        with C.QSignalBlocker(self.clip):
            self.clip.setChecked(False)
        self.show_document(doc, fit=True)
        if not self.desk.loading:
            self.desk.reset()
        self.title()

    def show_document(self, doc, *, fit=False):
        if not self.desk.loading:
            self.desk.invalidate()
        changed = doc.design is not self.doc.design or fit
        self.doc = doc
        self.error = ""
        try:
            self.issue = self.circuit.load(doc)
        except (ValueError, AttributeError, TypeError) as exc:
            self.issue = f"Electrical assignment unavailable: {exc}"
        if changed:
            self.conflicts.clear()
            self.inputs.clear()
            self.generation += 1
            version, sources = self.generation, dict(self.sources)
            if fit or doc.design is None:
                self.scene.reset()
            self.tree_model()
            self.grids = {g.plane.key for g in doc.assembly.ideal_grids} if doc.design else set()
            if self.scope not in self.nodes:
                self.scope = ""
            self.populate_mounts()
            if doc.design is not None:
                assembly = doc.assembly

                def display(result, error):
                    if version != self.generation:
                        return
                    if error:
                        self.error = error
                    else:
                        frame = fit or not self.scene.ready
                        self.scene.install(assembly, result)
                        self.layers_changed()
                        self.cut()
                        if frame:
                            self.scene.fit()
                if self.prepared is not None:
                    result, self.prepared = self.prepared, None
                    display(result, None)
                else:
                    self.scene.reset()
                    self.submit(lambda: meshes(assembly, verified_paths(sources, doc))
                                if version == self.generation else None, display)
        self.reindex()
        self.reset_editor()
        self.refresh()

    def tree_model(self):
        self.nodes = {}
        self.body_nodes = {}
        with C.QSignalBlocker(self.station):
            old = self.station.currentText()
            self.station.clear()
            if self.doc.design is not None:
                self.station.addItems([k for k, (p, _) in self.doc.assembly.instances.items()
                                       if isinstance(p, Multipole)])
                self.station.setCurrentText(old)
            if not self.station.count() and self.axis.currentIndex() == 3:
                self.axis.setCurrentIndex(2)
        with C.QSignalBlocker(self.tree):
            self.tree.clear()
            if self.doc.design is None:
                self.path = ""
                self.selected.clear()
                return
            a = self.doc.assembly
            root = W.QTreeWidgetItem(self.tree, [type(self.doc.design).__name__])
            self.nodes[""] = root
            root.setData(0, C.Qt.UserRole, ("", None))
            bodies = {key: [] for key in a.instances}
            for key, body in a.body_members:
                bodies[key].append(body.name)
            for path, (part, _) in a.instances.items():
                parent = root
                current = ""
                for segment in path.split("/"):
                    current = current + "/" + segment if current else segment
                    if current not in self.nodes:
                        node = W.QTreeWidgetItem(parent, [segment])
                        node.setData(0, C.Qt.UserRole, (current, None))
                        self.nodes[current] = node
                    parent = self.nodes[current]
                parent.setToolTip(0, path + "  /  " + type(part).__name__)
                for label in bodies[path] + [g.plane.name for g in getattr(part, "ideal_grids", ())]:
                    key = path, label
                    item = W.QTreeWidgetItem(parent, [label])
                    item.setData(0, C.Qt.UserRole, (path, key))
                    item.setToolTip(0, physical_name(key))
                    self.body_nodes[key] = item
            self.hidden.intersection_update(self.body_nodes)
            if self.path not in self.nodes:
                self.path = next(iter(a.instances), "")
            self.selected.intersection_update(self.body_nodes)
            self.tree.expandToDepth(1)
            if len(self.selected) == 1:
                key = next(iter(self.selected))
                self.path = key[0]
                self.tree.setCurrentItem(self.body_nodes[key])
            else:
                self.tree.setCurrentItem(self.nodes.get(self.scope, root))
        self.sync_visibility()
        self.filter()

    def populate_mounts(self):
        self.positions.clear()
        with C.QSignalBlocker(self.scopes):
            while self.scopes.count():
                self.scopes.removeTab(0)
            self.scopes.setTabData(self.scopes.addTab("Assembly"), "")
            if not self.doc.design:
                return
            a = self.doc.assembly
            for m in a.mounts:
                self.scopes.setTabData(self.scopes.addTab(m.name), m.name)
            for path in self.nodes:
                if not path:
                    continue
                prefix, _, key = path.rpartition("/")
                if prefix:
                    parent = owner(self.doc.design, prefix)[1]
                    if not isinstance(parent, Assembly):
                        continue
                else:
                    parent = a
                mount = next(m for m in parent.mounts if m.name == key)
                align = mount.placement if isinstance(mount.placement, Alignment) else None
                xyz = a.extract(path, installed=True).placement.translation_m
                row = W.QTreeWidgetItem(self.positions, [path, "Follow" if align else "Free",
                      *(f"{v*1000:.7g}" for v in xyz), f"{align.gap_m*1000:.6g}" if align else "—",
                      f"{align.relative_to}/{align.reference}" if align else "Parent origin"])
                row.setToolTip(0, path)

    def reselect_scope(self, index):
        if index >= 0 and index == self.scopes.currentIndex() and (
                self.selected or self.inputs or self.scope != self.scopes.tabData(index)):
            self.set_scope(self.scopes.tabData(index))

    def set_scope(self, path):
        if not self.drafts():
            self.show_selection()
            return
        self.scope = path
        self.path = path
        if not path and self.doc.design:
            self.path = next(iter(self.doc.assembly.instances), "")
        self.selected.clear()
        self.inputs.clear()
        self.hidden.clear()
        self.connections.active = None
        if path in self.nodes:
            self.tree.setCurrentItem(self.nodes[path])
        self.sync_visibility()
        self.reset_editor()
        self.refresh()
        if self.scene.ready:
            self.scene.fit()

    def select_member(self, i):
        if i >= 0:
            path, key = self.selection.itemData(i)
            if key:
                self.focus({key})
            else:
                self.set_scope(path)

    def show_selection(self):
        members = self.below(self.scope)
        label = self.scope or "Assembly"
        with C.QSignalBlocker(self.scopes):
            for i in range(self.scopes.count()):
                if self.scopes.tabData(i) == self.scope.partition("/")[0]:
                    self.scopes.setCurrentIndex(i)
                    break
        count = len(members-self.grids)
        self.scope_title.setText(f"{label}  /  {count} solid" + ("" if count == 1 else "s"))
        self.scope_title.setToolTip(self.scope_title.text())
        self.selection.clear()
        self.selection.addItem("All in " + label, (self.scope, None))
        for path in self.nodes:
            if path and path != self.scope and (not self.scope or path.startswith(self.scope+"/")):
                self.selection.addItem("Component  ·  " + path, (path, None))
        for k in self.body_nodes:
            if k in members:
                self.selection.addItem(physical_name(k), (k[0], k))
                if self.selected == {k}:
                    self.selection.setCurrentIndex(self.selection.count()-1)
        if len(self.selected) > 1:
            self.selection.setPlaceholderText(f"{len(self.selected)} selected")
            self.selection.setCurrentIndex(-1)
        self.selection.setEnabled(bool(members))
        self.selection.setToolTip(self.selection.currentText())
        self.back.setVisible(bool(self.scope))
        self.clear.setVisible(bool(self.selected or self.inputs))
        for i in range(self.positions.topLevelItemCount()):
            row = self.positions.topLevelItem(i)
            row.setSelected(row.text(0) == self.edit_path)
        c = self.circuit
        locks = len(c.wiring.locks) if c.wiring else 0
        self.counts.setText(f"{len(self.body_nodes)-len(self.grids)} solids + {len(self.grids)} grids  ·  "
                            f"{len(c.keys)} inputs  ·  {len(c.feeds)} groups  ·  {locks} phase locks")
        self.circuit.highlight(self.selected, self.inputs, self.selected or members)

    def switch_page(self, page):
        if not self.drafts():
            with C.QSignalBlocker(self.views):
                self.views.setCurrentIndex(self.lower.currentIndex())
            return
        with C.QSignalBlocker(self.desk.nav):
            self.desk.page = int(page != 0)
            self.desk.nav.setCurrentIndex(self.desk.page)
            self.views.setVisible(bool(page))
            self.desk.current_button.setVisible(bool(page and self.desk.forms.magnets.table.rowCount()))
        self.lower.setCurrentIndex(page)
        self.side.setCurrentIndex(int(page != 0))
        self.refresh()

    def refresh(self):
        if self.desk.nav.currentIndex() >= 2:
            self.show_selection()
            self.tick()
            return
        page = self.views.currentIndex()
        self.timebar.setVisible(page != 0)
        self.show_selection()
        if page:
            members = self.selected or self.below(self.scope)
            groups, keys = self.circuit.scope(members)
            if self.inputs and not self.selected:
                groups = [g for g in groups if self.inputs.intersection(self.circuit.feeds[g])]
                keys = [k for k in keys if any(k in self.circuit.feeds[g] for g in groups)]
            self.connections.populate(members, groups, keys, page == 2)
        self.tick()
        self.plot()

    def below(self, path):
        return {k for k in self.body_nodes if not path or k[0] == path or k[0].startswith(path + "/")}

    def invisible(self):
        return self.hidden | (set(self.body_nodes) - self.below(self.scope)) if self.scope else self.hidden

    def filter(self):
        needle = self.search.text().lower()
        filter_index(self.index, needle)
        for key, item in self.body_nodes.items():
            item.setHidden(needle not in physical_name(key).lower())
        for path, item in self.nodes.items():
            item.setHidden(needle not in path.lower() and not any(
                not self.body_nodes[k].isHidden() for k in self.below(path)))
        if needle:
            self.tree.expandAll()

    def sync_visibility(self):
        with C.QSignalBlocker(self.tree):
            for key, item in self.body_nodes.items():
                item.setCheckState(0, C.Qt.Unchecked if key in self.hidden else C.Qt.Checked)
            for path, item in self.nodes.items():
                keys = self.below(path)
                item.setCheckState(0, C.Qt.Checked if not keys & self.hidden else
                                   C.Qt.PartiallyChecked if keys - self.hidden else C.Qt.Unchecked)
        self.layers_changed()

    def toggle(self, item, _):
        self.toggled_item = item
        C.QTimer.singleShot(0, lambda: setattr(self, "toggled_item", None))
        path, key = item.data(0, C.Qt.UserRole)
        keys = {key} if key else self.below(path)
        if item.checkState(0) == C.Qt.Checked:
            self.hidden -= keys
        else:
            self.hidden |= keys
        self.sync_visibility()

    def reveal(self):
        self.set_scope("")

    def isolate(self):
        self.hidden = set(self.body_nodes) - (self.selected or self.below(self.scope))
        self.sync_visibility()
        self.scene.fit()

    def locate(self, item, column):
        if not self.drafts():
            return
        self.select_tree(item, column)
        self.desk.nav.setCurrentIndex(0)

    def select_tree(self, item, _):
        if item is self.toggled_item:
            return
        path, key = item.data(0, C.Qt.UserRole)
        if key is None and len(self.tree.selectedItems()) <= 1:
            self.set_scope(path)
            return
        keys = set()
        for node in self.tree.selectedItems():
            path_i, k = node.data(0, C.Qt.UserRole)
            keys.update({k} if k else self.below(path_i))
        self.focus(keys, path=path)

    def focus(self, keys, inputs=None, path=None):
        if not self.drafts():
            self.show_selection()
            return
        self.inputs = set(inputs or ())
        self.selected = set(keys) & self.body_nodes.keys()
        if self.scope and not self.selected.issubset(self.below(self.scope)):
            local = self.selected & self.below(self.scope)
            if self.inputs and local:
                self.selected = local
            else:
                self.scope = ""
                self.sync_visibility()
                self.scene.fit()
        k = next((k for k in self.body_nodes if k in self.selected), None)
        if path is not None or k:
            self.path = path if path is not None else k[0]
            if path is None:
                self.tree.clearSelection()
                for body in self.selected:
                    self.body_nodes[body].setSelected(True)
                self.tree.scrollToItem(self.body_nodes[k])
            self.reset_editor()
        self.connections.active = None
        self.refresh()

    def reset_editor(self):
        self.edit_path, part = owner(self.doc.design, self.path)
        self.caption.setText((self.edit_path or "Root")+"   /   "+type(part).__name__ if part else "Insert a part")
        self.editor.set_object(None if isinstance(part, Assembly) else part)
        self.move.setEnabled(False)
        self.align.setEnabled(False)
        self.freeze.setEnabled(False)
        self.placement.setText("Choose a mount or insert a component" if not part else "Independent design")
        if self.edit_path:
            prefix, _, key = self.edit_path.rpartition("/")
            parent = owner(self.doc.design, prefix)[1]
            mount = next(m for m in parent.mounts if m.name == key)
            align = mount.placement if isinstance(mount.placement, Alignment) else None
            self.move.setEnabled(not align)
            self.freeze.setEnabled(bool(align))
            self.align.setEnabled(parent.mounts[0].name != key)
            xyz = self.doc.assembly.extract(self.edit_path, installed=True).placement.translation_m
            ref = f"Follows {align.relative_to}/{align.reference}  ·  {align.gap_m*1000:g} mm" if align else "Free"
            self.placement.setText(ref + "\nLab XYZ   " + "   ".join(f"{v*1000:.7g}" for v in xyz) + " mm")
        uses = tuple(self.doc.design.uses(part)) if self.edit_path else ()
        self.shared.setChecked(False)
        self.shared.setVisible(len(uses) > 1)
        self.edit_hint = ("Linked: " + ", ".join(uses) if len(uses) > 1 else
                          "Select a child to edit dimensions." if isinstance(part, Assembly) else
                          "Reference window only. Set B separately in Fields." if isinstance(part, MagneticSector) else
                          "Double-click a value to edit.")
        self.preview_inputs()

    def drafts(self):
        if not self.editor.changed() and not self.connections.drive.changed():
            return True
        if W.QMessageBox.question(self, "Unapplied input", "Discard the pending property edits?",
                                  W.QMessageBox.Discard | W.QMessageBox.Cancel) == W.QMessageBox.Discard:
            self.reset_editor()
            self.connections.reset_drive()
            return True
        return False

    def commit(self, title, doc):
        if doc is None or doc is self.doc:
            return
        if doc.design is None or doc.design is self.doc.design:
            self.stack.push(Change(self, title, doc))
            return
        if self.circuit.keys or self.circuit.groups:
            doc.assembly.wiring()
        self.generation += 1
        version, cache, sources = self.generation, self.scene.cache.copy(), dict(self.sources)
        before = self.doc

        def finish(result, error):
            if version != self.generation or self.doc is not before:
                return
            if error:
                W.QMessageBox.warning(self, "Candidate rejected", error)
                return
            self.prepared = result
            self.stack.push(Change(self, title, doc))
        self.submit(lambda: meshes(doc.assembly, verified_paths(sources, doc), cache)
                    if self.generation == version else None, finish)

    def apply_part(self, part):
        if part is not None:
            doc = self.doc.replace_part(self.edit_path, part, shared=self.shared.isChecked())
            self.commit("Edit design", doc)

    def apply(self):
        if self.editor.changed():
            self.apply_part(self.editor.candidate())

    def special(self, make):
        if self.drafts():
            self.apply_part(make(self, self.editor.original))

    def insert(self, part):
        if self.drafts():
            self.commit("Add instance", new_mount(self, self.doc, part))

    def insert_file(self, replacing=False):
        data = open_document(self)
        if data:
            doc, _ = data
            if doc.channels and W.QMessageBox.question(self, "Insert geometry and wiring",
                    "Insert the design without the source working point?") != W.QMessageBox.Yes:
                return
            if replacing:
                if self.drafts():
                    self.apply_part(doc.design)
            else:
                self.insert(doc.design)

    def external(self, insert):
        value = W.QFileDialog.getOpenFileName(self, "STEP source", "", "STEP (*.step *.stp)")[0]
        if value and self.drafts():
            path = Path(value)
            source_id, ok = W.QInputDialog.getText(self, "External resource", "Source identity", text=path.stem)
            if ok:
                digest = bind_step(self.sources, source_id, path)
                if insert:
                    part = step_part(self, source_id, digest, list(source_members(path)))
                    if part:
                        self.insert(part)
                else:
                    self.show_document(self.doc, fit=True)

    def dependencies(self):
        self.report("External STEP dependencies", "\n".join(
            f"{m.source_id}   /   {m.member}\n{m.version}\n" for m in self.doc.references()) or "Self-contained")

    def mount(self, operation):
        if self.drafts():
            self.commit(operation, change_mount(self, self.doc, self.edit_path, operation))

    def connect_supply(self):
        if self.drafts():
            self.commit("Change wiring", wiring_dialog(self, self.doc))

    def supply(self):
        if not self.circuit.keys:
            raise ValueError(self.issue or "No independent supplies")
        if self.drafts():
            keys = self.circuit.keys
            k = self.connections.supply_key() if self.views.currentIndex() else None
            if not k:
                _, related = self.circuit.scope(self.selected or self.below(self.scope))
                k = next((k for k in keys if k in self.inputs), (related or keys)[0])
            self.commit("Edit supplies", edit_supplies(self, self.doc, keys, k))

    def seek(self, event):
        if event.xdata is not None:
            self.cursor.setValue(event.xdata)

    def scrub(self, step):
        self.cursor.setValue(self.start.value() + step/1000*(self.end.value()-self.start.value()))

    def tick(self):
        lo, hi = self.start.value(), self.end.value()
        if hi > lo:
            with C.QSignalBlocker(self.slider):
                self.slider.setValue(int(np.clip(1000*(self.cursor.value()-lo)/(hi-lo), 0, 1000)))
        self.volts, issue = self.circuit.update_time(self.doc, scaled(self.cursor.value(), 1e-6))
        self.paint()
        self.status()
        groups, _ = self.circuit.scope(self.selected)
        if issue:
            self.statusBar().showMessage(issue)
        elif len(groups) == 2 and set(groups) <= self.volts.keys():
            a, b = groups
            self.statusBar().showMessage(f"{physical_name(a)} - {physical_name(b)}  =  {self.volts[a]-self.volts[b]:.9g} V")
        if self.views.currentIndex():
            self.connections.tick()
        if self.views.currentIndex() == 2:
            self.move_cursor()

    def move_cursor(self):
        time = self.cursor.value()
        if self.marker and not self.wave.isHidden():
            self.marker.set_xdata([time]*2)
            self.wave.draw_idle()
        for item, kind, key, lane in self.lane_rows:
            values = self.circuit.supplies if kind == "input" else self.volts
            item.setText(3, voltage(values, key))
            if lane:
                lane.marker = (time-lane.lo)/(lane.hi-lane.lo)
                lane.update()

    def pick_lane(self, item, column):
        target = item.data(0, C.Qt.UserRole)
        if target:
            self.connections.choose(*target)

    def paint(self):
        mode = self.mode.currentText()
        voltage_mode = mode == "Potential"
        self.swatches.setVisible(mode == "Instance")
        self.limit.setVisible(voltage_mode)
        self.legend.setText("Blue −   /   0   /   + Red     Mesh unknown   /   clip ±" if voltage_mode else
                            "Drag to rotate   ·   Shift + drag to pan   ·   Wheel to zoom")
        self.legend.setToolTip(self.legend.text())
        if self.scene.ready:
            related = self.connections.related if self.views.currentIndex() else ()
            self.scene.style(mode, self.circuit.groups, self.volts, self.limit.value(), self.selected,
                             self.invisible(), self.opacity.value()/100, self.wire.isChecked(), self.frames.isChecked(),
                             self.circuit.feeds, self.conflicts, self.layers["Ideal grids"].isChecked(),
                             related, self.scope)

    def plot(self):
        page = self.views.currentIndex()
        if page == 0 and self.mount_tabs.currentIndex() == 1:
            self.section.figure.clear()
            ax = self.section.figure.subplots()
            ax.grid(True, color="#e2e8ef")
            if self.scene.ready:
                try:
                    self.scene.section(self.axis.currentIndex(), self.offset.value(), ax, self.station_pose())
                except ValueError as exc:
                    ax.set_title(str(exc), fontsize=9, wrap=True)
            self.section.draw_idle()
        if page != 2:
            return
        self.lanes.clear()
        self.lane_rows.clear()
        self.marker = None
        mode = self.quantity.currentText()
        lo, hi = self.start.value(), self.end.value()
        self.overlay.setEnabled(mode != "Difference")
        self.wave.setVisible(self.overlay.isChecked() or mode == "Difference")
        self.lanes.setVisible(self.wave.isHidden())
        c = self.connections
        self.plot_error = ""
        try:
            self.times, self.signals = samples(self.doc, self.circuit, c.groups, c.keys, lo, hi, mode)
            if not self.signals:
                self.plot_error = "No signals in this selection"
        except ValueError as exc:
            self.plot_error, self.signals = str(exc), {}
        if not self.wave.isHidden():
            self.draw_overlay()
            return
        self.lanes.headerItem().setText(1, f"{lo:g}  —  {(lo+hi)/2:g}  —  {hi:g} µs")
        self.lanes.headerItem().setText(0, f"{len(self.signals)} signals")
        if self.plot_error:
            W.QTreeWidgetItem(self.lanes, [self.plot_error]).setFirstColumnSpanned(True)
        for (kind, key), values in self.signals.items():
            label = physical_name(key).removeprefix(self.scope + "/")
            color = "#69b5ff" if kind == "input" else "#42dbc5"
            if not self.dark.isChecked():
                color = "#14629c" if kind == "input" else "#007466"
            item = W.QTreeWidgetItem(self.lanes, [label])
            item.setData(0, C.Qt.UserRole, (kind, key))
            item.setForeground(0, G.QColor(color))
            if kind == "group":
                info = ", ".join(k[1] for k in sorted(self.circuit.members[key] & c.bodies))
                item.setText(0, label + "\n" + textwrap.fill(info, 22))
            else:
                info = type(self.doc.channels[key]).__name__ if key in self.doc.channels else "Unassigned"
                item.setText(0, label + "\n" + info)
            item.setToolTip(0, f"{kind.title()}  ·  {label}\n{info}")
            lane = None
            if values is not None:
                lane = Lane(self.times, values, color)
                lane.seek.connect(self.cursor.setValue)
                self.lanes.setItemWidget(item, 1, lane)
                item.setText(2, f"{float(np.max(np.abs(values))) or 1.:.6g}")
            else:
                item.setText(1, "Unassigned or outside time range")
            self.lane_rows.append((item, kind, key, lane))
        self.move_cursor()

    def draw_overlay(self):
        self.wave.figure.clear()
        ax = self.wave.figure.subplots()
        for (kind, key), values in self.signals.items():
            if values is not None:
                label = " − ".join(map(physical_name, key)) if kind == "difference" else (
                    kind.title() + "  " + physical_name(key))
                ax.plot(self.times, values, label=label)
        if self.plot_error:
            ax.set_title(self.plot_error)
        elif not ax.lines:
            ax.set_title("No signals defined for this interval")
        elif len(ax.lines) <= 6:
            ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, color="#e2e8ef")
        ax.set(xlabel="Experiment time (µs)", ylabel="Voltage (V)")
        if self.end.value() > self.start.value():
            ax.set_xlim(self.start.value(), self.end.value())
        self.marker = ax.axvline(self.cursor.value(), color="#bb5734", linestyle="--")
        self.wave.draw_idle()

    def measure_frames(self):
        a = self.doc.assembly
        poses = {f"{k}/origin": pose for k, (_, pose) in a.instances.items()}
        poses.update({"Datum "+k: pose for k, pose in datums(a).items()})
        if self.scene.solids:
            poses.update({f"{k}/body/{b.name}": b.placement for k, b in a.solids("Model").members})
        for g in a.ideal_grids:
            poses["Grid "+physical_name(g.plane.key)] = g.placement
        result = form(self, "Measure in installed coordinates",
                      [("Datum A", choice(list(poses))), ("Local A (mm)", "0 0 0"),
                       ("Datum B", choice(list(poses))), ("Local B (mm)", "0 0 0")],
                      lambda k, a, l, b: (poses[k], numbers(a, 3, .001), poses[l], numbers(b, 3, .001)))
        if result:
            from dataclasses import replace
            a, x, b, y = result
            a = replace(a, translation_m=a.position(x))
            b = replace(b, translation_m=b.position(y))
            distance, angle, gap = a.separation(b)
            spacing = f"{gap*1000:.10g} mm" if gap is not None else "Non-parallel planes"
            self.report("Reference points and planes",
                        f"A (mm) {a.translation_m*1000}\nB (mm) {b.translation_m*1000}\n"
                        f"Distance {distance*1000:.10g} mm\nAngle between +Z axes {np.rad2deg(angle):.10g} deg\n"
                        f"Local XY planes through A and B    {spacing}")

    def check(self, selected):
        if not self.scene.ready:
            raise ValueError(self.error or "Wait for a design preview")
        members = self.selected or self.below(self.scope)
        solids = {k: v for k, v in self.scene.solids.items() if not selected or k in members}
        if not solids:
            raise ValueError("Select physical solids for a CAD check")
        revision = self.doc
        issue = self.issue

        def inspect():
            lines = [issue or "All potential groups assigned", "CAD dimensions in mm. Contact limit 0.00001 mm."]
            for k, shape in solids.items():
                lo, hi = bounds_m(shape)*1000
                lines.append(f"{physical_name(k)}    size {hi-lo}    min {lo}    max {hi}")
            overlaps, touching, gap = geometry_relations(solids, cross_instance_only=False)
            lines.insert(1, f"{len(overlaps)} overlaps   /   {len(touching)} contacts")
            pair = lambda keys: "  and  ".join(map(physical_name, keys))
            for keys, volume in overlaps.items():
                lines.append(f"Overlap {volume*1e9:.9g} mm³    {pair(keys)}")
            lines.extend("Contact    "+pair(keys) for keys in touching)
            if gap:
                lines.insert(2, f"Minimum positive gap {gap[0]*1000:.10g} mm    {pair(gap[1])}")
            return "\n".join(lines), {k for pair in overlaps for k in pair}

        def done(result, error):
            if revision is self.doc:
                if not error:
                    self.conflicts = result[1]
                    self.paint()
                self.report("Selected solids" if selected else "Design check", error or result[0])
        self.submit(inspect, done)

    def report(self, title, text):
        dialog = W.QDialog(self)
        dialog.setWindowTitle(title)
        layout = W.QVBoxLayout(dialog)
        content = W.QPlainTextEdit()
        content.setReadOnly(True)
        content.setPlainText(text)
        layout.addWidget(content)
        dialog.resize(780, 400)
        dialog.exec()
        dialog.deleteLater()

    def compare(self):
        result = open_document(self)
        if result:
            other, _ = result
            self.report("Inputs in SI   /   open revision -> selected file", "\n".join(input_changes(self.doc, other))
                        or "No differences in selected inputs")

    def confirm(self):
        return self.drafts() and ((self.stack.isClean() and not self.desk.dirty) or W.QMessageBox.question(
            self, "Unsaved revision", "Discard unsaved changes?",
            W.QMessageBox.Discard | W.QMessageBox.Cancel) == W.QMessageBox.Discard)

    def new(self, doc, label=""):
        if self.confirm():
            self.load(doc, None)
            if label:
                self.example = "Example   /   " + label
                self.title()

    def open_file(self, path=None):
        data = open_document(self, path)
        if data and self.confirm():
            self.load(*data)

    def save(self, scope="document"):
        if self.drafts():
            p = save_document(self, self.doc, scope)
            if p and scope == "document":
                self.file = p
                self.recent_files(p)
                self.stack.setClean()
                self.title()

    def extract(self):
        if self.drafts():
            part = self.doc.assembly.extract(self.path)
            save_document(self, Document(part), "design")

    def export(self, kind):
        if not self.drafts():
            return
        values = export_options(self, kind, self.scene.solids, self.start.value(), self.end.value(),
                                self.selected or self.below(self.scope), self.doc.assembly.ideal_grids)
        if values:
            path, options = values
            doc, sources = self.doc, dict(self.sources)

            def done(result, error):
                if error:
                    W.QMessageBox.warning(self, "Export stopped", error)
                else:
                    W.QMessageBox.information(self, "Offline delivery", f"Created {result}\n"
                        + ("STEP checked offline." if kind == "STEP" else "Native verification pending. No solver launched."))
            self.submit(lambda: deliver(doc, path, kind, sources=verified_paths(sources, doc), **options), done)

    def closeEvent(self, event):
        if self.jobs:
            self.statusBar().showMessage("Wait for pending operations before closing")
            event.ignore()
        elif self.confirm():
            if self.settings is not None:
                self.settings.setValue("layout", self.saveState())
                self.settings.setValue("geometry", self.saveGeometry())
                self.settings.setValue("dark", self.dark.isChecked())
                self.settings.setValue("columns", self.columns.saveState())
                self.settings.setValue("split", self.split.saveState())
            self.scene.view.close()
            event.accept()
        else:
            event.ignore()


DARK = """
QMainWindow, QDockWidget, QWidget, QMenuBar, QMenu, QStatusBar, QTabWidget::pane {
    background: #162431; color: #e2edf5; border-color: #324859; }
QToolBar, QMenuBar, QStatusBar { background: #0c1925; }
QMenu::item:selected, QMenuBar::item:selected, QComboBox QAbstractItemView::item:selected {
    background: #174949; color: #6df5dd; }
QHeaderView::section, QDockWidget::title { background: #1c3041; color: #b6cadd; }
QTreeWidget, QListWidget, QTableView, QLineEdit, QComboBox, QDoubleSpinBox, QPlainTextEdit, QSpinBox {
    background: #132230; color: #e0ecf4; alternate-background-color: #1a2c3b;
    selection-background-color: #195151; selection-color: #c6fff5; border-color: #334959; }
QTabBar::tab, QPushButton { background: #152431; color: #dce8f1; border-color: #354d5e; }
QTabBar::tab:selected, QPushButton:checked, QPushButton:hover {
    background: #113d3d; color: #5ff0db; border-color: #3aaba0; }
QWidget:disabled { color: #798d9e; }
QLabel#state, QLabel#brand { color: #65e9d7; }
QLabel#muted { color: #adbed0; }
QLabel#summary { background: #113b3d; color: #73ebd9; }
QLabel#phase { background: #322e49; color: #cbb5f7; }
QPushButton#input { background: #233952; border-color: #587ea7; color: #9dcaff; }
QPushButton#member, QPushButton#offset { background: #223544; border-color: #526878; color: #e0ebf4; }
QPushButton#group { background: #123b3e; border-color: #368b86; color: #76eedb; }
QPushButton#group:checked, QPushButton#member:checked, QPushButton#input:checked {
    background: #483521; color: #ffce86; border-color: #e5ab61; border-left: 4px solid #ffc773; }
QPushButton#group:hover, QPushButton#input:hover, QPushButton#member:hover { border-color: #8df6e3; }
QSplitter::handle { background: #354a59; }
QScrollBar { background: #12202d; border: 0; }
QScrollBar::handle { background: #466072; min-height: 22px; min-width: 22px; border-radius: 4px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QToolTip { background: #20394c; color: #ecf7ff; padding: 5px; border: 1px solid #4f6777; }
"""

STYLE = """
QMainWindow, QDockWidget, QToolBar { background: #edf2f6; color: #233649; }
QWidget { font: 14px 'Segoe UI'; color: #24394b; }
QMenuBar, QMenu { background: white; }
QMenuBar::item { padding: 4px 8px; }
QToolBar { padding: 5px; spacing: 4px; background: #0c1925; border: 0; }
QToolBar QToolButton, QLabel#brand { color: #f6f9ff; padding: 6px; border-radius: 4px; }
QToolBar QToolButton:hover { background: #37546b; }
QToolBar QToolButton:disabled { color: #8197a8; }
QToolBar QToolButton::menu-indicator { width: 0; }
QLabel#brand { font: bold 17px 'Segoe UI'; color: #75ddca; }
QLabel#heading { font: bold 14px 'Segoe UI'; padding: 4px; }
QLabel#muted { color: #557083; font: bold 12px 'Segoe UI'; padding: 3px; }
QDockWidget::title { background: #dce5ed; padding: 5px; font-weight: bold; }
QTabWidget::pane { border: 1px solid #d5dfe6; background: white; }
QTabBar::tab { background: #edf2f6; padding: 5px 10px; margin-right: 3px; border: 1px solid #c8d6e0; border-radius: 4px; }
QTabBar#pages::tab { padding: 7px 15px; font-weight: bold; border: 0; }
QTabBar#scopes::tab { padding: 4px 9px; border: 0; }
QTabBar::tab:selected, QPushButton:checked { background: #d4efeb; color: #096f67; border-color: #087c78; }
QTreeWidget, QListWidget, QTableView { background: white; alternate-background-color: #f6f9fb; border: 1px solid #d7e1e9;
              selection-background-color: #ccece9; selection-color: #0e4b54; }
QTreeWidget::item { padding: 4px 2px; }
QHeaderView::section { padding: 5px; border: 0; border-right: 1px solid #e2e8ed; background: #edf2f6; }
QLineEdit, QComboBox, QPushButton, QDoubleSpinBox { border: 1px solid #bbcbd6; border-radius: 4px;
                                                 background: white; padding: 4px 7px; }
QPushButton:hover { border-color: #108984; background: #effcf9; }
QPushButton#input, QPushButton#group, QPushButton#member, QPushButton#offset {
    text-align: left; padding: 4px 8px; font-size: 13px; }
QPushButton#primary { background: #087c78; color: white; }
QLabel#state { color: #08706c; font-weight: bold; }
QLabel#summary, QLabel#phase { padding: 9px; background: #d4efeb; color: #105359; border-radius: 5px; }
QStatusBar { background: #f9fbfd; }
QSplitter::handle { background: #c6d5e0; }
QSplitter::handle:hover { background: #29ac9c; }
"""


def main():
    app = W.QApplication(sys.argv)
    app.setApplicationName("MSDesign")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(C.Qt.ColorScheme.Light)

    def show_error(kind, error, tb):
        if sys.stderr:
            traceback.print_exception(kind, error, tb)
        W.QMessageBox.warning(app.activeWindow(), "Check design", str(error) or kind.__name__)

    sys.excepthook = show_error
    window = Window(Path(sys.argv[1]) if len(sys.argv) > 1 else None, settings=C.QSettings("MSDesign", "ResearchDesktop"))
    window.show()
    return app.exec()
