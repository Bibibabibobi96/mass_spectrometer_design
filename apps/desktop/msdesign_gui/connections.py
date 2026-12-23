"""Linked views of the selected installation. Edits go back through the document."""
from PySide6 import QtCore as C, QtWidgets as W
from msdesign.geometry.electrodes import physical_name as name

from .editors import Inputs, button, choice, panel
from .traces import Traces, phase_links, table, voltage


class Connections(W.QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.circuit = window.circuit
        self.active = None
        self.traces = Traces()
        self.traces.chosen.connect(self.choose)
        self.overview = table(["Component", "Members", "Groups", "Inputs", "Phase locks"])
        self.overview.itemClicked.connect(lambda row, _: window.set_scope(row.data(0, C.Qt.UserRole)))
        self.matrix = table(["Group"])
        self.matrix.itemClicked.connect(self.matrix_pick)
        self.diagram = W.QTabWidget()
        self.diagram.addTab(self.overview, "Overview")
        self.diagram.addTab(self.traces, "Trace")
        self.diagram.addTab(self.matrix, "Matrix")
        self.diagram.setCurrentIndex(1)
        self.diagram_title = W.QLabel()
        self.diagram_title.setObjectName("heading")
        self.diagram.setCornerWidget(self.diagram_title, C.Qt.TopLeftCorner)
        self.phase = W.QLabel()
        self.phase.setObjectName("phase")
        self.phase.setWordWrap(True)
        self.phase.setMaximumHeight(70)
        self.selector = choice([])
        self.selector.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.selector.activated.connect(lambda i: self.choose(*self.selector.itemData(i), locate=True))
        self.heading = W.QLabel()
        self.heading.setObjectName("heading")
        self.reading = W.QLabel()
        self.reading.setObjectName("summary")
        self.breakdown = table(["Input", "Gain", "Contribution"])
        self.breakdown.itemClicked.connect(lambda r, _: self.follow(r))
        self.member_list = table(["Connected members", "Type"])
        self.member_list.itemClicked.connect(lambda r, _: self.choose("member", r.data(0, C.Qt.UserRole)))
        self.drive = Inputs()
        self.apply = button("Apply", self.apply_drive)
        self.apply.setObjectName("primary")
        self.controls = panel([button("Revert", self.reset_drive), self.apply])
        self.jump = button("Waveform settings  ↗", self.wave_settings)
        self.edit_wiring = button("Edit wiring…", window.connect_supply)
        self.details = W.QTabWidget()
        self.details.addTab(panel(self.selector, self.reading, self.drive, self.controls, self.breakdown,
                                  self.member_list, self.jump), "Details")
        self.details.addTab(self.circuit, "Table")
        self.details.setCornerWidget(self.heading, C.Qt.TopLeftCorner)
        layout = W.QVBoxLayout(self)
        layout.addWidget(self.details)
        layout.addWidget(self.phase)
        layout.addWidget(self.edit_wiring)
        layout.addWidget(button("Edit supplies…", window.supply))
        self.groups, self.keys, self.bodies = [], [], set()

    def populate(self, bodies, groups, keys, waves):
        w, c = self.window, self.circuit
        self.bodies, self.groups, self.keys = bodies, groups, keys
        self.waves = waves
        self.heading.setText("Drive editor  " if waves else "Connections  ")
        self.edit_wiring.setVisible(not waves)
        self.jump.setVisible(not waves)
        self.selector.clear()
        for kind, entries in (("group", groups), ("input", keys)):
            for k in entries:
                self.selector.addItem(f"{kind.title()}  ·  {name(k)}", (kind, k))
        self.selector.setEnabled(self.selector.count() > 0)
        self.links = phase_links(c, c.scope(w.below(w.scope))[1])
        self.phase.setText("Phase reference\n" + self.links)
        self.phase.setToolTip(self.links)
        self.phase.setVisible(bool(self.links))
        if not waves:
            label = w.scope or "Assembly"
            self.diagram_title.setText(f"{label}  /  Connection trace   ")
            self.diagram_title.setToolTip(f"{label}   ·   {len(groups)} groups   ·   {len(keys)} inputs")
            self.traces.populate(c, bodies, groups, w.scope, w.grids)
            self.overview.clear()
            for path in w.nodes:
                if not path or path.rpartition("/")[0] != w.scope:
                    continue
                members = bodies & w.below(path)
                if members:
                    gs, ks = c.scope(members)
                    item = W.QTreeWidgetItem(self.overview, [path, str(len(members)), str(len(gs)),
                                             str(len(ks)), phase_links(c, ks) or "—"])
                    item.setData(0, C.Qt.UserRole, path)
            if not self.overview.topLevelItemCount() and w.scope:
                item = W.QTreeWidgetItem(self.overview, [w.scope, str(len(bodies)), str(len(groups)),
                                          str(len(keys)), self.links or "—"])
                item.setData(0, C.Qt.UserRole, w.scope)
            self.matrix.clear()
            self.matrix.setColumnCount(3+len(keys))
            self.matrix.setHeaderLabels(["Group", "V", "Offset (V)", *map(name, keys)])
            for g in groups:
                row = c.wiring.rows[g]
                item = W.QTreeWidgetItem(self.matrix, [name(g), "", f"{row.offset_v:g}",
                       *(f"{row.gains[k]:+g}" if k in row.gains else "" for k in keys)])
                item.setToolTip(0, c.wiring.describe(g))
        current = next((("input", k) for k in keys if k in w.inputs), self.active)
        if current not in [self.selector.itemData(i) for i in range(self.selector.count())]:
            current = None
        if waves and keys and (not current or current[0] == "group"):
            current = ("input", keys[0])
        self.inspect(current or self.selector.currentData())

    def matrix_pick(self, item, column):
        if column >= 3 and item.text(column):
            self.choose("input", self.keys[column-3])
        else:
            self.choose("group", self.groups[self.matrix.indexOfTopLevelItem(item)])

    def follow(self, item):
        target = item.data(0, C.Qt.UserRole)
        if target:
            self.choose(*target, locate=True)

    def choose(self, kind, key, *, locate=False):
        if kind == "member":
            self.window.focus({key})
            return
        if self.window.drafts():
            self.inspect((kind, key))
            self.details.setCurrentIndex(0)
            self.window.paint()
            if locate:
                if self.waves:
                    for item, role, k, _ in self.window.lane_rows:
                        if key == k and role == kind:
                            self.window.lanes.setCurrentItem(item)
                            self.window.lanes.scrollToItem(item)
                else:
                    self.diagram.setCurrentWidget(self.traces)
                    self.traces.locate(kind, key)
        else:
            self.sync_selector()

    def sync_selector(self):
        for i in range(self.selector.count()):
            if self.selector.itemData(i) == self.active:
                self.selector.setCurrentIndex(i)
                break

    def inspect(self, active):
        self.active = active
        self.sync_selector()
        w, c = self.window, self.circuit
        self.breakdown.clear()
        self.member_list.clear()
        self.related = set()
        self.reading.setText("No electrical connections")
        self.jump.setEnabled(False)
        self.reset_drive()
        if not active:
            return
        kind, key = active
        group = kind == "group"
        self.traces.highlight(kind, key, w.selected)
        self.breakdown.setHeaderLabels(["Input", "Gain", "Contribution"] if group else
                                       ["Group", "Gain", "Total"])
        affected = [key] if group else [g for g in self.groups if key in c.feeds[g]]
        for g in affected:
            row = c.wiring.rows[g]
            for k in c.feeds[g] if group else [key]:
                label = name(k if group else g)
                item = W.QTreeWidgetItem(self.breakdown, [label, f"{row.gains[k]:+g}", ""])
                item.setData(0, C.Qt.UserRole, ("input", k) if group else ("group", g))
                item.setToolTip(0, label)
            if group:
                W.QTreeWidgetItem(self.breakdown, ["Offset", "", f"{row.offset_v:g} V"])
            for member in sorted(c.members[g]):
                self.related.add(member)
                item = W.QTreeWidgetItem(self.member_list, [name(member),
                                            "Ideal grid" if member in w.grids else "Solid"])
                item.setData(0, C.Qt.UserRole, member)
                item.setSelected(member in w.selected)
        self.jump.setEnabled(not group or bool(c.feeds[key]))
        self.tick()

    def supply_key(self):
        if self.active:
            kind, key = self.active
            if kind == "input":
                return key
            if self.circuit.feeds[key]:
                return self.circuit.feeds[key][0]

    def wave_settings(self):
        key = self.supply_key()
        if key and self.window.drafts():
            self.active = "input", key
            self.window.views.setCurrentIndex(2)

    def reset_drive(self):
        key = self.active[1] if self.active and self.active[0] == "input" and self.waves else None
        wave = self.window.doc.channels.get(key)
        self.drive.set_object(wave)
        self.drive.setVisible(wave is not None)
        self.controls.setVisible(wave is not None)
        self.member_list.setVisible(wave is None)
        self.breakdown.setMaximumHeight(146 if wave else 16777215)

    def apply_drive(self):
        if self.drive.changed():
            new = self.window.doc.assign({self.active[1]: self.drive.candidate()})
            self.window.commit("Edit waveform", new)

    def tick(self):
        w, c = self.window, self.circuit
        if not self.waves:
            self.traces.tick(c.supplies, w.volts)
            for i, g in enumerate(self.groups):
                self.matrix.topLevelItem(i).setText(1, voltage(w.volts, g))
        if self.active:
            kind, key = self.active
            group = kind == "group"
            values = w.volts if group else c.supplies
            label = "Group voltage" if group else type(w.doc.channels[key]).__name__ if key in w.doc.channels else "Unassigned"
            self.reading.setText(f"{label}   ·   {w.cursor.value():g} µs     {voltage(values, key)}")
            for i in range(self.breakdown.topLevelItemCount()):
                item = self.breakdown.topLevelItem(i)
                target = item.data(0, C.Qt.UserRole)
                if target:
                    k = target[1]
                    value = voltage(w.volts, k) if not group else (
                        f"{c.supplies[k]*c.wiring.rows[key].gains[k]:.7g} V" if k in c.supplies else "—")
                    item.setText(2, value)
