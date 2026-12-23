"""Cross-selection by scientific keys. Only the public wiring evaluates group potentials."""
from dataclasses import replace
from math import degrees

import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
from msdesign.assemblies.assembly import Assembly
from msdesign.fields.drive import RFDrive, PulseDrive, Ramp, SampledDrive, Segments, StaticDrive, SumDrive, Sweep
from msdesign.fields.wiring import PhaseLock
from msdesign.geometry.electrodes import physical_name as name

from .editors import Inputs, button, buttons, choice, edit, form, scaled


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

    def samples():
        path = W.QFileDialog.getOpenFileName(dialog, "Two columns, time (s) and voltage (V)")[0]
        if path:
            times, volts = np.loadtxt(path, unpack=True)
            return replace(templates["Sampled"], time_s=times, samples=volts)

    def compose(action):
        try:
            if action == "Load samples":
                result = samples()
            else:
                if inputs.original is None:
                    raise ValueError("Choose an initial waveform before adding a term or segment")
                wave = inputs.candidate()
                switch = action == "Append segment"
                choices = [k for k, d in templates.items() if d and not isinstance(d, (Segments, SumDrive))]
                rows = [("Add waveform", choice(choices + ["From samples"]))]
                if switch:
                    rows.append(("Switch at (us)", "1"))
                values = form(dialog, action, rows, lambda *args: args)
                if not values:
                    return
                term = samples() if values[0] == "From samples" else templates[values[0]]
                if term is None:
                    return
                term = edit(dialog, action + "   /   " + values[0], term)
                if term is None:
                    return
                if switch:
                    edges, pieces = (wave.switches_s, wave.pieces) if isinstance(wave, Segments) else ((), (wave,))
                    result = Segments((*edges, scaled(values[1], 1e-6)), (*pieces, term))
                else:
                    current = wave.pieces[-1] if isinstance(wave, Segments) else wave
                    terms = current.terms if isinstance(current, SumDrive) else (current,)
                    result = SumDrive((*terms, term))
                    if isinstance(wave, Segments):
                        result = replace(wave, pieces=(*wave.pieces[:-1], result))
            if result is not None:
                inputs.set_object(result)
                kinds.setCurrentText("Sampled" if action == "Load samples" else "Custom")
        except (ValueError, TypeError, OSError) as exc:
            W.QMessageBox.warning(dialog, "Check waveform", str(exc))

    def apply():
        remember()
        return doc.assign(changes)

    kinds.textActivated.connect(lambda k: inputs.set_object(doc.channels.get(active)
                                                            if k == "Current" else templates[k]))
    names.currentRowChanged.connect(change)
    layout.addWidget(names, 0, 0, 3, 1)
    layout.addWidget(kinds, 0, 1)
    kinds.addItem("Custom")
    kinds.model().item(kinds.count()-1).setEnabled(False)
    for i, label in enumerate(("Load samples", "Add term to last", "Append segment"), 2):
        layout.addWidget(button(label+"...", lambda _, a=label: compose(a)), 0, i)
    layout.addWidget(inputs, 1, 1, 1, 4)
    layout.addWidget(W.QLabel("RF uses single-pole peak volts. Edit phase-locked pairs together."), 2, 1, 1, 4)
    layout.addWidget(buttons(dialog, apply), 3, 0, 1, 5)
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
    if a.shared is None:
        actions.insert(0, "Use independent inputs")

    def connect(action, first, second, phase, label):
        x, y = options[first], options[second]
        links, locks = dict(a.shared or ()), a.locks
        platform = a.platform
        if action == "Use independent inputs":
            pass
        elif action == "Share A from B":
            links[x] = y
        elif action == "Phase lock B to A":
            locks = (*locks, PhaseLock(x, y, np.deg2rad(float(phase))))
        elif action == "Restore independent A":
            if x not in links:
                raise ValueError("Select a shared input as A")
            links.pop(x)
        elif action == "Remove phase lock on B":
            locks = tuple(t for t in locks if t.follower != y)
        else:
            platform = (x[0], label) if action == "Float all on platform at A" else None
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
        self.wiring = None
        self.members = {}
        self.supplies = {}

    def select(self, row, column):
        self.selected.emit(*row.data(0, C.Qt.UserRole))

    def load(self, doc):
        self.keys, self.groups, self.rows, self.table = (), {}, [], None
        self.feeds = {}
        self.wiring = None
        self.members = {}
        for tree in self.tables:
            tree.clear()
        if doc.design is None:
            return ""
        if not doc.assembly.ideal_grids and not any(
                p.electrodes for p, _ in doc.assembly.instances.values()):
            return "Mechanical or reference geometry only. No electrical terminals."
        geo, wiring, groups, self.keys = doc.electrical()
        self.wiring = wiring
        self.feeds = {g: tuple(sorted(wiring.rows[g].gains)) for g in groups}
        terminals = {(n, e.body.name): tuple((n, t) for t in e.terminals) for n, e in geo.members}
        for grid in doc.assembly.ideal_grids:
            terminals[grid.plane.key] = ((grid.plane.instance, grid.group),)
        # A spatial potential cannot be represented by one solid color.
        self.groups = {k: v[0] if len(v) == 1 else None for k, v in terminals.items()}

        def add(i, labels, members, inputs, key=None, slot=None):
            item = W.QTreeWidgetItem(self.tables[i], labels)
            for j, s in enumerate(labels):
                item.setToolTip(j, s)
            item.setData(0, C.Qt.UserRole, (members, inputs))
            self.rows.append((item, members, inputs, key, slot))

        by_group = self.members = {g: set() for g in groups}
        physical = geo.groups.keys()
        for k, linked in terminals.items():
            label = name(k) + ("  [ideal]" if k not in physical else "  [graded]" if len(linked) > 1 else "")
            for g in linked:
                by_group[g].add(k)
                add(0, [label, name(g), "", wiring.describe(g)], {k}, set(wiring.rows[g].gains), g, 2)
        for g in groups:
            add(1, [name(g), "", wiring.describe(g)], by_group[g], set(wiring.rows[g].gains), g, 1)
        for k in self.keys:
            feeds = [g for g in groups if k in wiring.rows[g].gains]
            wave = type(doc.channels[k]).__name__ if k in doc.channels else "Unassigned"
            add(2, [name(k), "", wave, ", ".join(map(name, feeds))],
                set().union(*(by_group[g] for g in feeds)), {k}, k, 1)
        for g in groups:
            row = wiring.rows[g]
            add(3, ["Connection", name(g), wiring.describe(g)], by_group[g], set(row.gains))
        for lock in wiring.locks:
            add(3, ["Phase lock", name(lock.reference), name(lock.follower), f"{degrees(lock.phase_rad):g}"],
                set(), {lock.reference, lock.follower})
        missing = [name(k) for k in self.keys if k not in doc.channels]
        self.table = wiring.preview(doc.channels)
        if missing:
            return "Unassigned: " + ", ".join(missing)
        return ""

    def scope(self, bodies):
        """Retain installed order and include supplies shared from outside this subtree."""
        groups = [g for g, members in self.members.items() if not members.isdisjoint(bodies)]
        keys = {k for g in groups for k in self.feeds[g]}
        return groups, [k for k in self.keys if k in keys]

    def highlight(self, selected, inputs, bodies=None):
        _, keys = self.scope(bodies) if bodies is not None else ((), self.keys)
        for tree in self.tables:
            tree.clearSelection()
        seen = set()
        for row, members, drives, *_ in self.rows:
            tree = row.treeWidget()
            row.setHidden(bodies is not None and (members.isdisjoint(bodies) if members else
                                                  drives.isdisjoint(keys)))
            match = drives & inputs if inputs and tree is self.tables[2] else members & selected
            if match and not row.isHidden():
                row.setSelected(True)
                if tree not in seen:
                    tree.scrollToItem(row)
                    seen.add(tree)

    def update_time(self, doc, time_s):
        volts, supplies, issues = {}, {}, []
        self.supplies = supplies
        for k, d in doc.channels.items():
            try:
                supplies[k] = d.voltage_v(time_s)
            except ValueError as exc:
                issues.append(f"{name(k)}: {exc}")
        table = self.table
        if issues:
            table = doc.wiring.preview({k: doc.channels[k] for k in supplies})
        if table:
            volts = table.voltages_v(time_s)
        for row, _, _, key, column in self.rows:
            if column is not None:
                values = supplies if row.treeWidget() is self.tables[2] else volts
                row.setText(column, f"{values[key]:.9g}" if key in values else "—")
        return volts, "   ".join(issues)
