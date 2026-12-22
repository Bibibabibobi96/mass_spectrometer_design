"""MSDesign Desktop. One editable revision, one installation and one absolute clock."""
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("QT_API", "pyside6")
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np

from msdesign.adapters.cadquery.queries import bounds_m
from msdesign.adapters.cadquery.solids import source_members
from msdesign.adapters.cadquery.step import geometry_relations
from msdesign.assemblies.assembly import datums
from msdesign.assemblies.assembly import Assembly
from msdesign.geometry.electrodes import physical_name
from msdesign.model_io import differences

from . import __version__
from .document import Document
from .editors import Inputs, button, choice, form, numbers, scaled
from .electrical import Circuit, edit_supplies, wiring_dialog
from .examples import COMPONENTS, EXAMPLES, SHAPES, shape_example
from .export import deliver
from .files import bind_step, open_document, save_document, export_options, verified_paths
from .installation import boolean_part, change_mount, edit_side, new_mount, owner, step_part, terminals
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


def panel(*widgets):
    area = W.QWidget()
    layout = W.QVBoxLayout(area)
    layout.setContentsMargins(6, 4, 6, 4)
    for w in widgets:
        if isinstance(w, list):
            row = W.QHBoxLayout()
            for item in w:
                row.addWidget(item)
            layout.addLayout(row)
        else:
            layout.addWidget(w)
    return area


class Window(W.QMainWindow):
    def __init__(self, path=None):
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
        self.edit_path = self.path = ""
        self.setDockOptions(W.QMainWindow.AllowTabbedDocks | W.QMainWindow.AnimatedDocks)
        self.resize(1500, 900)
        self.setStyleSheet(STYLE)
        self.views = W.QTabWidget()
        self.setCentralWidget(self.views)
        self.scene = Viewport()
        self.scene.picked.connect(lambda k: self.focus({k}))
        self.scene.view.view_isometric()
        self.mode = choice(["Instance", "Metal", "Group", "Supply", "Potential"])
        self.mode.currentIndexChanged.connect(self.paint)
        self.limit = number(150., " V")
        self.limit.setMinimum(.000001)
        self.limit.valueChanged.connect(self.paint)
        self.legend = W.QLabel("Rotation with left drag   /   wheel to zoom")
        self.opacity = W.QSlider(C.Qt.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(100)
        self.opacity.setMaximumWidth(110)
        self.opacity.valueChanged.connect(self.paint)
        self.wire = W.QCheckBox("Wire")
        self.frames = W.QCheckBox("Axes")
        for check in (self.wire, self.frames):
            check.toggled.connect(self.paint)
        self.views.addTab(panel([self.mode, self.wire, self.frames, self.opacity,
                                button("Fit", self.scene.fit)], self.scene,
                                [self.legend, self.limit]), "3D model")
        self.axis = choice(["X", "Y", "Z"])
        self.offset = number(0., " mm")
        self.section = FigureCanvasQTAgg(Figure(layout="constrained"))
        self.axis.currentIndexChanged.connect(self.plot)
        self.offset.valueChanged.connect(self.plot)
        self.views.addTab(panel([W.QLabel("Plane normal"), self.axis, self.offset], self.section), "Section")
        self.wave = FigureCanvasQTAgg(Figure(layout="constrained"))
        self.wave.mpl_connect("button_press_event", self.seek)
        self.start, self.end = number(0., " us"), number(4., " us")
        for field in (self.start, self.end):
            field.valueChanged.connect(self.plot)
        self.quantity = choice(["Supplies", "Groups", "Difference"])
        self.quantity.currentIndexChanged.connect(self.plot)
        self.views.addTab(panel([self.quantity, self.start, self.end], self.wave), "Waveforms")
        self.tree = W.QTreeWidget()
        self.tree.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.header().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.itemClicked.connect(self.select_tree)
        self.tree.itemChanged.connect(self.toggle)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Find an instance or body")
        self.search.textChanged.connect(self.filter)
        self.dock("Model", C.Qt.LeftDockWidgetArea, panel(self.search, self.tree,
                  [button("Isolate", self.isolate), button("Show all", self.reveal)]), 210)
        self.editor = Inputs()
        self.caption = W.QLabel()
        self.caption.setWordWrap(True)
        self.shared = W.QCheckBox("Edit all linked uses")
        self.affected = W.QLabel()
        self.affected.setWordWrap(True)
        apply = button("Apply", self.apply)
        apply.setObjectName("primary")
        self.dock("Properties", C.Qt.RightDockWidgetArea,
                  panel(self.caption, self.editor, self.shared, self.affected,
                        [button("Revert", self.reset_editor), apply]), 337)
        self.circuit = Circuit()
        self.circuit.selected.connect(self.focus)
        self.circuit.edit.connect(self.supply)
        self.cursor = number(0., " us")
        self.cursor.valueChanged.connect(self.tick)
        self.slider = W.QSlider(C.Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self.scrub)
        self.dock("Electrical", C.Qt.BottomDockWidgetArea,
                  panel([button("Edit supplies...", self.supply), button("Wiring...", self.connect_supply),
                         W.QLabel("Experiment time"), self.cursor, self.slider], self.circuit), 228)
        self.views.currentChanged.connect(self.plot)
        self.state = W.QLabel()
        self.state.setObjectName("state")
        self.statusBar().addPermanentWidget(self.state)
        self.actions()
        if path:
            self.load(Document(None), None)
        else:
            self.new(EXAMPLES["Tandem quadrupoles"](), "Tandem quadrupoles")
        if path:
            C.QTimer.singleShot(0, lambda: self.open_file(path))

    def dock(self, title, area, widget, size):
        dock = W.QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        orientation = C.Qt.Vertical if area == C.Qt.BottomDockWidgetArea else C.Qt.Horizontal
        self.resizeDocks([dock], [size], orientation)

    def actions(self):
        bar = self.addToolBar("Design")
        bar.setMovable(False)
        mark = W.QLabel("  MSDesign    ")
        mark.setObjectName("brand")
        bar.addWidget(mark)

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
        action(file, "Open...", self.open_file, "Ctrl+O", True)
        examples = file.addMenu("Examples")
        for title, factory in EXAMPLES.items():
            action(examples, title, lambda f=factory, n=title: self.new(f(), n))
        action(file, "Save as...", self.save, "Ctrl+S", True)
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
        for op in ("Move", "Align", "Freeze", "Linked copy", "Independent copy", "Rename", "Remove"):
            action(install, op, lambda s=op: self.mount(s))
        action(edit, "Boolean tool...", lambda: self.special(boolean_part))
        action(edit, "Free part connections...", lambda: self.special(terminals))
        action(edit, "Edit one mirror...", lambda: self.special(edit_side))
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
        action(check, "External STEP dependencies...", self.dependencies)
        action(check, "Check design", lambda: self.check(False), "F6", True)
        view = self.menuBar().addMenu("&View")
        for d in self.findChildren(W.QDockWidget):
            view.addAction(d.toggleViewAction())
        for s in ("isometric", "xy", "xz", "yz"):
            action(view, s.upper(), getattr(self.scene.view, "view_"+s))
        action(view, "Fit", self.scene.fit, "F")

    def title(self):
        label = self.file.name if self.file else self.example or "Untitled"
        self.setWindowTitle(f"{label}{'' if self.stack.isClean() else ' *'}   |   MSDesign Desktop   v{__version__}")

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
                           f"{len(self.circuit.keys)} supplies    /    Offline  ")
        message = self.error or self.issue
        self.statusBar().showMessage(message)
        self.statusBar().setToolTip(message)

    def load(self, doc, path):
        self.example = ""
        self.file = path
        self.stack.clear()
        self.path = next(iter(doc.assembly.instances)) if doc.design is not None else ""
        self.hidden.clear()
        self.selected.clear()
        self.inputs.clear()
        self.show_document(doc, fit=True)
        self.title()

    def show_document(self, doc, *, fit=False):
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
            if doc.design is not None:
                assembly = doc.assembly

                def display(result, error):
                    if version != self.generation:
                        return
                    if error:
                        self.error = error
                    else:
                        self.scene.install(assembly, result, fit or not self.scene.ready)
                        self.paint()
                        self.plot()
                if self.prepared is not None:
                    result, self.prepared = self.prepared, None
                    display(result, None)
                else:
                    self.scene.reset()
                    self.submit(lambda: meshes(assembly, verified_paths(sources, doc))
                                if version == self.generation else None, display)
        self.reset_editor()
        self.circuit.highlight(self.selected, self.inputs)
        self.tick()
        self.plot()

    def tree_model(self):
        self.nodes = {}
        self.body_nodes = {}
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
                self.path = next(iter(a.instances))
            self.selected.intersection_update(self.body_nodes)
            if not self.selected:
                self.selected = set(list(self.body_nodes)[:1])
            self.tree.expandToDepth(1)
            if len(self.selected) == 1:
                key = next(iter(self.selected))
                self.path = key[0]
                self.tree.setCurrentItem(self.body_nodes[key])
            else:
                self.tree.setCurrentItem(self.nodes[self.path])
        self.sync_visibility()
        self.filter()

    def below(self, path):
        return {k for k in self.body_nodes if not path or k[0] == path or k[0].startswith(path + "/")}

    def filter(self):
        needle = self.search.text().lower()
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
        self.paint()
        self.plot()

    def toggle(self, item, _):
        path, key = item.data(0, C.Qt.UserRole)
        keys = {key} if key else self.below(path)
        if item.checkState(0) == C.Qt.Checked:
            self.hidden -= keys
        else:
            self.hidden |= keys
        self.sync_visibility()

    def reveal(self):
        self.hidden.clear()
        self.sync_visibility()

    def isolate(self):
        self.hidden = set(self.body_nodes) - self.selected
        self.sync_visibility()

    def select_tree(self, item, _):
        path, key = item.data(0, C.Qt.UserRole)
        keys = set()
        for node in self.tree.selectedItems():
            path_i, k = node.data(0, C.Qt.UserRole)
            keys.update({k} if k else self.below(path_i))
        self.focus(keys, path=path)

    def focus(self, keys, inputs=None, path=None):
        if not self.drafts():
            return
        self.selected = set(keys)
        self.inputs = set(inputs) if inputs is not None else set()
        if path is not None or keys:
            k = next((k for k in self.body_nodes if k in keys), None)
            self.path = path if path is not None else k[0]
            if path is None:
                self.tree.clearSelection()
                for body in keys:
                    self.body_nodes[body].setSelected(True)
                self.tree.scrollToItem(self.body_nodes[k])
            self.reset_editor()
        self.circuit.highlight(self.selected, self.inputs)
        self.tick()
        self.plot()

    def reset_editor(self):
        self.edit_path, part = owner(self.doc.design, self.path)
        self.caption.setText((self.edit_path or "Root")+"   /   "+type(part).__name__ if part else "Insert a part")
        self.editor.set_object(None if isinstance(part, Assembly) else part)
        uses = tuple(self.doc.design.uses(part)) if self.edit_path else ()
        self.shared.setChecked(False)
        self.shared.setVisible(len(uses) > 1)
        self.affected.setText(("Linked: " + ", ".join(uses)) if len(uses) > 1 else
                              "Select a child to edit dimensions." if isinstance(part, Assembly) else
                              "Double-click a value to edit.")
        self.affected.setToolTip(self.affected.text())

    def drafts(self):
        if not self.editor.changed():
            return True
        if W.QMessageBox.question(self, "Unapplied input", "Discard the pending property edits?",
                                  W.QMessageBox.Discard | W.QMessageBox.Cancel) == W.QMessageBox.Discard:
            self.reset_editor()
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
            k = next((k for k in keys if k in self.inputs), keys[0])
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
        groups = [g for g in self.circuit.feeds if any(self.circuit.groups.get(k) == g for k in self.selected)]
        if issue:
            self.statusBar().showMessage(issue)
        elif len(groups) == 2 and set(groups) <= self.volts.keys():
            a, b = groups
            self.statusBar().showMessage(f"{physical_name(a)} - {physical_name(b)}  =  {self.volts[a]-self.volts[b]:.9g} V")
        if self.views.currentIndex() == 2:
            if self.marker:
                self.marker.set_xdata([self.cursor.value()]*2)
                self.wave.draw_idle()
            else:
                self.plot()

    def paint(self):
        mode = self.mode.currentText()
        voltage = mode == "Potential"
        self.limit.setVisible(voltage)
        self.legend.setText("Blue -   /   0   /   + Red     Gray unknown   /   clip ±" if voltage else
                            "Drag to rotate    /    wheel to zoom    /    pick a body")
        if self.scene.ready:
            self.scene.style(mode, self.circuit.groups, self.volts, self.limit.value(), self.selected,
                             self.hidden, self.opacity.value()/100, self.wire.isChecked(), self.frames.isChecked(),
                             self.circuit.feeds, self.conflicts)

    def plot(self):
        page = self.views.currentIndex()
        if not page:
            return
        canvas = self.section if page == 1 else self.wave
        canvas.figure.clear()
        ax = canvas.figure.subplots()
        ax.grid(True, color="#e2e8ef")
        if page == 1:
            if self.scene.ready:
                self.scene.section(self.axis.currentIndex(), self.offset.value(), ax)
        else:
            self.marker = None
            lo, hi = self.start.value(), self.end.value()
            if hi <= lo:
                ax.set_title("Choose an increasing time window")
            else:
                groups = [g for g in self.circuit.feeds if g in {self.circuit.groups.get(k) for k in self.selected}]
                keys = self.inputs or {s for g in groups for s in self.circuit.feeds[g]}
                samples = np.linspace(scaled(lo, 1e-6), scaled(hi, 1e-6), 1601)
                traces = {}
                mode = self.quantity.currentText()
                try:
                    edges = np.array([s for d in self.doc.channels.values() for s in d.breaks_s
                                      if samples[0] < s <= samples[-1]])
                    times = np.unique(np.concatenate([samples, edges, np.nextafter(edges, -np.inf)]))
                    if mode == "Supplies":
                        for k in self.circuit.keys:
                            if k in self.doc.channels and (not keys or k in keys):
                                traces[physical_name(k)] = self.doc.channels[k].voltage_v(times)
                    else:
                        if self.circuit.table is None or not set(groups or self.circuit.feeds) <= self.circuit.table.groups:
                            raise ValueError("Assign the selected groups first")
                        if mode == "Difference" and len(groups) != 2:
                            raise ValueError("Select two groups with Ctrl in the model tree")
                        values = [self.circuit.table.voltages_v(t) for t in times]
                        traces = {physical_name(g): np.array([v[g] for v in values])
                                  for g in (groups or self.circuit.feeds)}
                        if mode == "Difference":
                            a, b = traces
                            traces = {a+" - "+b: traces[a]-traces[b]}
                    for label, y in traces.items():
                        ax.plot(times*1e6, y, label=label)
                    if 0 < len(edges) < 40:
                        for t in np.unique(edges):
                            ax.axvline(t*1e6, color="#8796a3", lw=.6, ls=":")
                except ValueError as exc:
                    ax.set_title(str(exc), fontsize=9, wrap=True)
                if ax.lines and traces:
                    ax.legend(fontsize=8, loc="upper right")
                elif not self.doc.channels and mode == "Supplies":
                    ax.set_title("Assign an independent supply")
                ax.set(xlabel="Experiment time (us)", ylabel=mode+" (V)", xlim=(lo, hi))
                self.marker = ax.axvline(self.cursor.value(), color="#bb5734", linestyle="--")
        canvas.draw_idle()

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
        solids = {k: v for k, v in self.scene.solids.items() if not selected or k in self.selected}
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
            paths = [path for field in ("design", "channels") for path in
                     differences(getattr(self.doc, field), getattr(other, field), (field,))]
            self.report("Changed independent inputs", "\n".join("/".join(map(str, path)) for path in paths)
                        or "No differences in selected inputs")

    def confirm(self):
        return self.drafts() and (self.stack.isClean() or W.QMessageBox.question(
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
                self.stack.setClean()
                self.title()

    def extract(self):
        if self.drafts():
            part = self.doc.assembly.extract(self.path)
            save_document(self, Document(part), "design")

    def export(self, kind):
        if not self.drafts():
            return
        values = export_options(self, kind, self.scene.solids, self.start.value(), self.end.value())
        if values:
            path, options = values
            doc, sources = self.doc, dict(self.sources)

            def done(result, error):
                if error:
                    W.QMessageBox.warning(self, "Export stopped", error)
                else:
                    W.QMessageBox.information(self, "Offline delivery", f"Created {result}\nNo solver launched.")
            self.submit(lambda: deliver(doc, path, kind, sources=verified_paths(sources, doc), **options), done)

    def closeEvent(self, event):
        if self.jobs:
            self.statusBar().showMessage("Wait for pending operations before closing")
            event.ignore()
        elif self.confirm():
            self.scene.view.close()
            event.accept()
        else:
            event.ignore()


STYLE = """
QMainWindow, QDockWidget, QToolBar { background: #edf2f6; color: #233649; }
QWidget { font: 9pt 'Segoe UI'; color: #24394b; }
QMenuBar, QMenu { background: white; }
QToolBar { padding: 5px; spacing: 4px; background: #182f43; border: 0; }
QToolBar QToolButton, QLabel#brand { color: #f6f9ff; padding: 6px; border-radius: 4px; }
QToolBar QToolButton:hover { background: #37546b; }
QToolBar QToolButton:disabled { color: #8197a8; }
QToolBar QToolButton::menu-indicator { width: 0; }
QLabel#brand { font: bold 12pt 'Segoe UI'; color: #75ddca; }
QDockWidget::title { background: #dce5ed; padding: 5px; font-weight: bold; }
QTabWidget::pane { border: 1px solid #d5dfe6; background: white; }
QTabBar::tab { background: #edf2f6; padding: 7px 13px; }
QTabBar::tab:selected { background: white; border-top: 2px solid #087c78; }
QTreeWidget { background: white; alternate-background-color: #f6f9fb; border: 1px solid #d7e1e9;
              selection-background-color: #ccece9; selection-color: #0e4b54; }
QTreeWidget::item { padding: 3px 1px; }
QHeaderView::section { padding: 5px; border: 0; border-right: 1px solid #e2e8ed; background: #edf2f6; }
QLineEdit, QComboBox, QPushButton { border: 1px solid #bbcbd6; border-radius: 4px;
                                                 background: white; padding: 4px 7px; }
QPushButton:hover { border-color: #108984; background: #effcf9; }
QPushButton#primary { background: #087c78; color: white; }
QLabel#state { color: #08706c; font-weight: bold; }
QStatusBar { background: #f9fbfd; }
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
    window = Window(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    window.show()
    return app.exec()
