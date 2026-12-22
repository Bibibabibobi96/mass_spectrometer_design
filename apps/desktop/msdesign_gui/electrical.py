"""Cross-selection by scientific keys. Only the public wiring evaluates group potentials."""
from dataclasses import replace
from math import degrees

import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
from msdesign.assemblies.assembly import Assembly
from msdesign.fields.drive import RFDrive, PulseDrive, Ramp, SampledDrive, Segments, StaticDrive, SumDrive, Sweep
from msdesign.fields.wiring import PhaseLock
from msdesign.geometry.electrodes import physical_name as name

from .editors import Inputs, button, buttons, choice, form


def edit_supplies(parent, doc, keys, selected):
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("Independent supplies   /   absolute experiment time")
    dialog.resize(780, 480)
    layout = W.QGridLayout(dialog)
    names = W.QListWidget()
    names.addItems(list(map(name, keys)))
    names.setMaximumWidth(255)
    inputs = Inputs()
    rf = RFDrive(100., 1e6)
    templates = {"Unassigned": None, "DC": StaticDrive(0.), "RF": rf,
                 "RF envelope": RFDrive(Ramp(0., 4e-6, 100., 0., "linear"), 1e6),
                 "Frequency sweep": RFDrive(100., Sweep(0., 10e-6, 1e6, 2e6)),
                 "Pulse": PulseDrive(10., 1e-6, 2e-6), "Ramp": Ramp(0., 1e-6, 0., 20., "linear"),
                 "RF quench": Segments((2e-6,), (replace(rf, stop_s=2e-6),
                                               Ramp(2e-6, 3e-6, 0., 20., "linear"))),
                 "DC + RF": SumDrive((StaticDrive(1.), rf)),
                 "Sampled": SampledDrive(np.array([0., 1e-6]), np.array([0., 1.]), 0., 0., None,
                                         "linear", "reject", 1)}
    kinds = choice(["Current", *templates])
    changes = {}
    active = None

    def remember():
        if active is not None:
            changes[active] = inputs.candidate() if inputs.original is not None else None

    def change(row):
        nonlocal active
        try:
            remember()
        except Exception as exc:
            with C.QSignalBlocker(names):
                names.setCurrentRow(keys.index(active))
            W.QMessageBox.warning(dialog, "Check inputs", str(exc))
            return
        active = keys[row]
        with C.QSignalBlocker(kinds):
            kinds.setCurrentIndex(0)
        inputs.set_object(changes.get(active, doc.channels.get(active)))

    def load():
        path = W.QFileDialog.getOpenFileName(dialog, "Two columns, time (s) and voltage (V)")[0]
        if path:
            try:
                times, volts = np.loadtxt(path, unpack=True)
                inputs.set_object(replace(templates["Sampled"], time_s=times, samples=volts))
                with C.QSignalBlocker(kinds):
                    kinds.setCurrentText("Sampled")
            except Exception as exc:
                W.QMessageBox.warning(dialog, "Check samples", str(exc))

    def apply():
        remember()
        return doc.assign(changes)

    kinds.textActivated.connect(lambda k: inputs.set_object(doc.channels.get(active)
                                                            if k == "Current" else templates[k]))
    names.currentRowChanged.connect(change)
    layout.addWidget(names, 0, 0, 3, 1)
    layout.addWidget(kinds, 0, 1)
    layout.addWidget(button("Load samples...", load), 0, 2)
    layout.addWidget(inputs, 1, 1, 1, 2)
    layout.addWidget(W.QLabel("Choose a template to replace the current waveform. Edit locked pairs together."), 2, 1, 1, 2)
    layout.addWidget(buttons(dialog, apply), 3, 0, 1, 3)
    names.setCurrentRow(keys.index(selected) if selected in keys else 0)
    return dialog.result_value if dialog.exec() else None


def wiring_dialog(parent, doc):
    a = doc.design
    if not isinstance(a, Assembly):
        raise ValueError("Select a free assembly. Named designs own their wiring.")
    raw = replace(a, shared=(), locks=(), platform=None).wiring()
    if not raw:
        raise ValueError("No independent supply inputs")
    options = {name(k): k for k in raw.input_order(raw.rows)}
    actions = ["Share A from B", "Phase lock B to A", "Restore independent A", "Remove phase lock on B",
               "Float all on platform at A", "Remove platform"]

    def connect(action, first, second, phase, label):
        x, y = options[first], options[second]
        links, locks = dict(a.shared or ()), a.locks
        platform = a.platform
        if action == actions[0]:
            links[x] = y
        elif action == actions[1]:
            locks = (*locks, PhaseLock(x, y, np.deg2rad(float(phase))))
        elif action == actions[2]:
            links.pop(x)
        elif action == actions[3]:
            locks = tuple(t for t in locks if t.follower != y)
        else:
            platform = (x[0], label) if action == actions[4] else None
        result = replace(doc, design=replace(a, shared=tuple(links.items()), locks=locks, platform=platform))
        result.electrical()
        return result

    return form(parent, "Assembly wiring   /   unassign a supply before merging",
                [("Operation", choice(actions)), ("Input A", choice(list(options))), ("Input B", choice(list(options))),
                 ("Phase B - A (deg)", 0), ("Platform name", "platform")], connect)


class Circuit(W.QTabWidget):
    selected = C.Signal(object, object)
    edit = C.Signal()

    def __init__(self):
        super().__init__()
        self.tables = []
        for title, headers in (("Electrodes", ["Body or ideal grid", "Group", "V", "Connection"]),
                               ("Groups", ["Potential group", "V", "Connection"]),
                               ("Supplies", ["Independent supply", "V", "Waveform", "Feeds"]),
                               ("Wiring", ["Type", "A", "B", "B - A (deg)"])):
            table = W.QTreeWidget()
            table.setRootIsDecorated(False)
            table.setAlternatingRowColors(True)
            table.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
            table.setHeaderLabels(headers)
            table.itemClicked.connect(self.select)
            for i, label in enumerate(headers):
                table.setColumnWidth(i, 100 if label == "V" else 205)
            self.tables.append(table)
            self.addTab(table, title)
        self.tables[2].itemDoubleClicked.connect(lambda *_: self.edit.emit())
        self.keys, self.groups, self.rows = (), {}, []
        self.table = None
        self.feeds = {}

    def select(self, row, column):
        self.selected.emit(*row.data(0, C.Qt.UserRole))

    def load(self, doc):
        self.keys, self.groups, self.rows, self.table = (), {}, [], None
        self.feeds = {}
        for tree in self.tables:
            tree.clear()
        if doc.design is None:
            return ""
        if not doc.assembly.ideal_grids and not any(
                p.electrodes for p, _ in doc.assembly.instances.values()):
            return "Mechanical or reference geometry only. No electrical terminals."
        geo, wiring, groups, self.keys = doc.electrical()
        self.feeds = {g: tuple(sorted(wiring.rows[g].gains)) for g in groups}
        self.groups = {k: (k[0], g) for k, g in geo.groups.items()}
        for grid in doc.assembly.ideal_grids:
            self.groups[grid.plane.key] = (grid.plane.instance, grid.group)

        def add(i, labels, members, inputs, key=None, slot=None):
            item = W.QTreeWidgetItem(self.tables[i], labels)
            for j, s in enumerate(labels):
                item.setToolTip(j, s)
            item.setData(0, C.Qt.UserRole, (members, inputs))
            self.rows.append((item, members, inputs, key, slot))

        by_group = {g: set() for g in groups}
        for k, g in self.groups.items():
            by_group[g].add(k)
        physical = geo.groups.keys()
        for k, g in self.groups.items():
            label = name(k) + ("  [ideal]" if k not in physical else "")
            add(0, [label, name(g), "", wiring.describe(g)], {k}, set(wiring.rows[g].gains), g, 2)
        for g in groups:
            add(1, [name(g), "", wiring.describe(g)], by_group[g], set(wiring.rows[g].gains), g, 1)
        for k in self.keys:
            feeds = [g for g in groups if k in wiring.rows[g].gains]
            wave = type(doc.channels[k]).__name__ if k in doc.channels else "Unassigned"
            add(2, [name(k), "", wave, ", ".join(map(name, feeds))],
                set().union(*(by_group[g] for g in feeds)), {k}, k, 1)
        for g, row in wiring.rows.items():
            add(3, ["Connection", name(g), wiring.describe(g)], by_group[g], set(row.gains))
        for lock in wiring.locks:
            add(3, ["Phase lock", name(lock.reference), name(lock.follower), f"{degrees(lock.phase_rad):g}"],
                set(), {lock.reference, lock.follower})
        missing = [name(k) for k in self.keys if k not in doc.channels]
        self.table = wiring.preview(doc.channels)
        if missing:
            return "Unassigned: " + ", ".join(missing)
        return ""

    def highlight(self, selected, inputs):
        for tree in self.tables:
            tree.clearSelection()
        seen = set()
        for row, members, drives, *_ in self.rows:
            tree = row.treeWidget()
            match = drives & inputs if inputs and tree is self.tables[2] else members & selected
            if match:
                row.setSelected(True)
                if tree not in seen:
                    tree.scrollToItem(row)
                    seen.add(tree)

    def update_time(self, doc, time_s):
        volts, supplies, issue = {}, {}, ""
        try:
            if self.table:
                volts = self.table.voltages_v(time_s)
            for k, d in doc.channels.items():
                supplies[k] = d.voltage_v(time_s)
        except ValueError as exc:
            issue = str(exc)
        for row, _, _, key, column in self.rows:
            if column is not None:
                values = supplies if row.treeWidget() is self.tables[2] else volts
                row.setText(column, f"{values[key]:.9g}" if key in values else "—")
        return volts, issue
