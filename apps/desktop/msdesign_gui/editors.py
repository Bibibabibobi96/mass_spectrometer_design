"""Input editors. Keep drafts local until all related changes can be applied together."""
from dataclasses import is_dataclass, replace
from decimal import Decimal, InvalidOperation
from math import degrees
from typing import get_args
import json

import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from msdesign.geometry.curves import BSplineCurve
from msdesign.geometry.placement import Placement
from msdesign.physics.parameters import parameters, updated_inputs


def button(text, call):
    b = W.QPushButton(text)
    b.clicked.connect(call)
    return b


def panel(*widgets):
    area = W.QWidget()
    layout = W.QVBoxLayout(area)
    layout.setContentsMargins(6, 4, 6, 4)
    for w in widgets:
        if isinstance(w, list):
            row = W.QHBoxLayout()
            for item in w:
                if item is None:
                    row.addStretch()
                else:
                    row.addWidget(item)
            layout.addLayout(row)
        else:
            layout.addWidget(w, int(isinstance(w, (W.QSplitter, W.QStackedWidget))))
    return area


def choice(items):
    control = W.QComboBox()
    control.addItems(items)
    return control


def buttons(dialog, validate):
    box = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)

    def commit():
        try:
            dialog.result_value = validate()
            dialog.accept()
        except Exception as error:
            W.QMessageBox.warning(dialog, "Check inputs", str(error))

    box.accepted.connect(commit)
    box.rejected.connect(dialog.reject)
    dialog.finished.connect(dialog.deleteLater)
    return box


def form(parent, title, rows, convert):
    dialog = W.QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(410)
    layout = W.QFormLayout(dialog)
    fields = []
    for label, x in rows:
        field = x if isinstance(x, W.QWidget) else W.QLineEdit(str(x))
        fields.append(field)
        layout.addRow(label, field)

    def values():
        return convert(*(f.currentText() if isinstance(f, W.QComboBox) else
                         f.isChecked() if isinstance(f, W.QCheckBox) else f.text() for f in fields))

    layout.addRow(buttons(dialog, values))
    return dialog.result_value if dialog.exec() else None


def scaled(value, factor):
    """Round once after converting display units so a pulse edge stays on its exact SI time."""
    try:
        return float(Decimal(str(value))*Decimal(str(factor)))
    except InvalidOperation as exc:
        raise ValueError("Enter a number") from exc


def numbers(s, count, factor=1.):
    v = tuple(scaled(x, factor) for x in s.replace(",", " ").split())
    if len(v) != count or not np.isfinite(v).all():
        raise ValueError(f"Enter {count} finite values separated by spaces")
    return v


def pose_dialog(parent, pose):
    from scipy.spatial.transform import Rotation
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("Move / rotate in parent frame")
    grid = W.QGridLayout(dialog)
    mode = choice(["Absolute placement", "Relative displacement"])
    grid.addWidget(mode, 0, 0, 1, 4)
    for i, label in enumerate("XYZ", 1):
        grid.addWidget(W.QLabel(label), 1, i)
    xyz, angles = [], []
    for row, title, fields in ((2, "Position (mm)", xyz), (3, "Rotation (deg)", angles)):
        grid.addWidget(W.QLabel(title), row, 0)
        for i in range(3):
            fields.append(W.QLineEdit())
            grid.addWidget(fields[-1], row, i+1)
    grid.addWidget(W.QLabel("Fixed X, then Y, then Z about the mount origin. Translation uses parent axes."), 4, 0, 1, 4)
    rotation = Rotation.from_matrix(pose.rotation).as_euler("xyz", degrees=True)
    absolute = [format(v, ".15g") for v in (*pose.translation_m*1000, *rotation)]
    fields = xyz + angles
    drafts = [absolute, ["0"]*6]

    def show_mode(i):
        drafts[1-i] = [f.text() for f in fields]
        for field, value in zip(fields, drafts[i]):
            field.setText(value)

    def convert():
        relative = mode.currentIndex()
        values = [f.text() for f in fields]
        translation = pose.translation_m.copy()
        for i, v in enumerate(values[:3]):
            if relative:
                translation[i] += scaled(v, .001)
            elif v != absolute[i]:
                translation[i] = scaled(v, .001)
        matrix = pose.rotation
        if relative or values[3:] != absolute[3:]:
            change = Rotation.from_euler("xyz", list(map(float, values[3:])), degrees=True).as_matrix()
            matrix = change @ matrix if relative else change
        return Placement(matrix, translation)

    for field, v in zip(fields, absolute):
        field.setText(v)
    mode.currentIndexChanged.connect(show_mode)
    grid.addWidget(buttons(dialog, convert), 5, 0, 1, 4)
    return dialog.result_value if dialog.exec() else None


def _scaled(value, factor):
    if isinstance(value, (tuple, list)):
        return tuple(_scaled(x, factor) for x in value)
    if type(value) in (float, int) and factor != 1.:
        return scaled(value, factor)
    return value


def _text(value, scale):
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return json.dumps(_scaled(value, scale), allow_nan=False)


def display_scale(info):
    """Use the same dimensions in the design tree and in parameter studies."""
    unit = info.get("display_unit") or info.get("unit") or ""
    return unit, info.get("display_factor", 1.) * {"mm": 1000., "deg": degrees(1.), "µs": 1e6}.get(unit, 1.)


def quantity_label(info, default):
    title = info.get("label", default)
    unit = "m" if info.get("unit") == "1" else info.get("unit")
    return title.rsplit(" ", 1)[0] if unit and title.lower().endswith(" "+unit.lower()) else title


def axis_display(key, quantities):
    """Use recorded units for detached results. Absent metadata leaves the stored values intact."""
    info = quantities.get(key, {})
    unit, factor = display_scale(info)
    if unit == "1":
        return key + " (dimensionless)", factor
    if factor == 1.:
        return key, factor
    title = " · " + quantity_label(info, "") if info.get("label") else ""
    return f"{key}{title} ({unit})", factor


class ValueDelegate(W.QStyledItemDelegate):
    def displayText(self, value, locale):
        if isinstance(value, str) and "." in value:
            try:
                return format(float(value), ".14g")
            except ValueError:
                pass
        return super().displayText(value, locale)

    def createEditor(self, parent, option, index):
        if index.column() != 1:
            return None
        values = index.data(C.Qt.UserRole)
        if values:
            editor = choice(values)
            editor.setParent(parent)
            return editor
        return super().createEditor(parent, option, index)


class Inputs(W.QTreeWidget):
    def __init__(self):
        super().__init__()
        self.setHeaderLabels(["Input", "Value", "Unit"])
        self.setItemDelegate(ValueDelegate(self))
        self.setAlternatingRowColors(True)
        self.setColumnWidth(0, 157)
        self.setColumnWidth(1, 120)
        self.setIndentation(13)
        self.itemDoubleClicked.connect(self.special)
        self.original = None
        self.entries = {}
        self._electrodes = {}

    def set_object(self, obj):
        self.clear()
        self.derived = None
        self.original, self.entries, self._electrodes = obj, {}, {}
        if obj is None:
            return

        advanced = []

        def fields(parent, owner, trail, normalized=False):
            group = None
            rows = sorted(parameters(owner), key=lambda row: (bool(row[2].get("electrode_changes")),
                                                               bool(row[2].get("advanced"))))
            for k, value, info in rows:
                target = parent
                if normalized and info.get("unit") == "m":
                    info = info | dict(unit="1", display_unit="1")
                if info.get("advanced"):
                    if group is None:
                        group = W.QTreeWidgetItem(parent, ["Advanced"])
                        advanced.append(group)
                    target = group
                if axes := info.get("display_axes"):
                    for i, (axis, x) in enumerate(zip(axes, value, strict=True)):
                        label = info["label"]+" "+axis.upper()
                        add(target, i, x, info | {"label": label}, (*trail, k, i), owner)
                else:
                    add(target, k, value, info, (*trail, k), owner, normalized=normalized)

        def add(parent, name, value, meta, trail, owner=obj, *, normalized=False):
            title = quantity_label(meta, str(name))
            unit, scale = display_scale(meta)
            factor = meta.get("display_factor", 1.)
            item = W.QTreeWidgetItem(parent, [title, "", ""])
            hint = str(meta.get("hint", title))
            if factor == 2.:
                hint += "\nFull dimension. The model stores half the dimension in metres."
            if unit == "1":
                hint += "\nDimensionless. Physical scales are applied when resolving the profile."
            item.setToolTip(0, hint)
            if meta.get("electrode_changes"):
                item.setText(0, "Local changes")
                self._edit_electrodes(item, owner, trail, value, get_args(meta["annotation"])[0], add)
                return
            if is_dataclass(value):
                item.setText(1, type(value).__name__)
                fields(item, value, trail, normalized or meta.get("unit") == "1")
                if isinstance(value, Placement):
                    self.setItemWidget(item, 1, button("Move / rotate…", lambda: self._pose(trail)))
                return
            if isinstance(value, tuple) and any(is_dataclass(x) or (
                    isinstance(x, tuple) and any(is_dataclass(v) for v in x)) for x in value):
                for i, x in enumerate(value):
                    label = x[0] if isinstance(x, tuple) and x and isinstance(x[0], str) else (
                        getattr(x, "name", "") or str(i+1))
                    add(item, label, x, meta | {"label": label}, (*trail, i), normalized=normalized)
                return
            s = _text(value, scale)
            item.setText(1, s)
            item.setToolTip(1, s)
            item.setText(2, unit)
            item.setFlags(item.flags() | C.Qt.ItemIsEditable)
            options = ("true", "false") if isinstance(value, bool) else meta.get("choices")
            variants = get_args(meta.get("annotation"))
            if str in variants and type(None) in variants:
                item.setData(0, C.Qt.UserRole, True)
            if options:
                item.setData(1, C.Qt.UserRole, list(map(str, options)))
            self.entries[trail] = item, s, scale, value

        fields(self, obj, ())
        self.expandToDepth(0)
        for item in advanced:
            item.setExpanded(False)

    def show_installed(self, rows, title):
        """Read-only values from the same resolved assembly as the preview."""
        if self.original is None:
            return
        with C.QSignalBlocker(self):
            if self.derived is None:
                self.derived = W.QTreeWidgetItem(self, ["Installed values"])
            self.derived.takeChildren()
            self.derived.setHidden(not rows)
            self.derived.setText(1, title)
            for label in rows:
                item = W.QTreeWidgetItem(self.derived, [label])
                item.setFirstColumnSpanned(True)
                item.setToolTip(0, label)

    def _edit_electrodes(self, item, owner, trail, original, kind, add):
        """Address drafts by name so removing one row never renumbers another."""
        selected = {}
        self._electrodes[trail] = original, selected
        picker = W.QComboBox()
        picker.setPlaceholderText("Add electrode…")
        self.setItemWidget(item, 1, picker)

        def refresh():
            picker.clear()
            picker.addItems([name for name in owner.editable_electrodes if name not in selected])
            picker.setCurrentIndex(-1)
            self.itemChanged.emit(item, 1)

        def insert(change):
            key = (*trail, change.name)
            selected[change.name] = change
            row = W.QTreeWidgetItem(item, [change.name])

            def remove():
                del selected[change.name]
                for path in tuple(self.entries):
                    if path[:len(key)] == key:
                        del self.entries[path]
                item.removeChild(row)
                refresh()

            self.setItemWidget(row, 1, button("Remove", remove))
            for k, v, info in parameters(change):
                if k == "profile" and getattr(owner, "route", None) is None:
                    self._rod_profile(row, owner, selected, change, key, info, add)
                elif k != "name" and (v is not None or info["annotation"] == (float | None)):
                    add(row, k, v, info, (*key, k), change)
            row.setExpanded(True)
            return row

        def select(name):
            row = insert(kind(name=name))
            item.setExpanded(True)
            refresh()
            self.scrollToItem(row, W.QAbstractItemView.PositionAtCenter)

        for change in original:
            insert(change)
        picker.textActivated.connect(select)
        refresh()

    def _rod_profile(self, row, owner, selected, change, key, info, add):
        """A local replacement is a separate input. Inheriting removes its dimensions."""
        from msdesign.components.multipole import Round, Ellipse, Equipotential
        r = owner.aperture_m
        profiles = {"Inherit": None, "Round": Round(r/3), "Ellipse": Ellipse(r/3, r/4),
                    "Equipotential": Equipotential(np.pi/(4*owner.order), 2*r, 1.e-7)}
        for profile in (owner.profile, change.profile):
            if profile is not None:
                profiles[type(profile).__name__] = profile
        item = W.QTreeWidgetItem(row, ["Profile"])
        combo = choice(list(profiles))
        combo.setToolTip("Inherit follows the array. A local profile starts from the shown dimensions.")
        self.setItemWidget(item, 1, combo)
        combo.setCurrentText(type(change.profile).__name__ if change.profile is not None else "Inherit")
        path = (*key, "profile")

        def choose(name):
            for entry in tuple(self.entries):
                if entry[:len(path)] == path:
                    del self.entries[entry]
            item.takeChildren()
            profile = profiles[name]
            selected[change.name] = replace(change, profile=profile)
            if profile is not None:
                add(item, "profile", profile, info, path)
                item.child(0).setExpanded(True)
            item.setExpanded(True)
            self.itemChanged.emit(item, 1)

        combo.textActivated.connect(choose)
        choose(combo.currentText())

    def changed(self):
        return (any(item.text(1) != s for item, s, _, _ in self.entries.values())
                or any(tuple(rows.values()) != old for old, rows in self._electrodes.values()))

    def _pose(self, trail):
        try:
            def read(k):
                item, _, scale, _ = self.entries[(*trail, k)]
                return _scaled(json.loads(item.text(1)), 1./scale)

            pose = pose_dialog(self, Placement(read("rotation"), read("translation_m")))
            if pose is not None:
                for k in ("rotation", "translation_m"):
                    item, _, scale, _ = self.entries[(*trail, k)]
                    item.setText(1, _text(getattr(pose, k), scale))
        except (TypeError, ValueError) as exc:
            W.QMessageBox.warning(self, "Check placement", str(exc))

    def candidate(self):
        patches = {}

        def branch(trail):
            node = patches
            for key in trail[:-1]:
                node = node.setdefault(key, {})
            return node

        for trail, (item, s, scale, original) in self.entries.items():
            raw = item.text(1)
            if raw == s:
                continue
            try:
                if item.data(0, C.Qt.UserRole):
                    value = None if raw == "null" else raw
                elif isinstance(original, str):
                    value = raw
                else:
                    value = _scaled(json.loads(raw), 1./scale)
                    if isinstance(original, np.ndarray):
                        value = np.asarray(value, dtype=original.dtype)
                branch(trail)[trail[-1]] = value
            except ValueError as exc:
                raise ValueError(f"{item.text(0)}: use a number, true/false, null or a JSON array") from exc

        for trail, (original, rows) in self._electrodes.items():
            node = branch(trail)
            edits = node.get(trail[-1], {})
            if edits or tuple(rows.values()) != original:
                node[trail[-1]] = tuple(updated_inputs(x, edits.get(k, {})) for k, x in rows.items())
        return updated_inputs(self.original, patches)

    def special(self, item, column):
        for trail, (row, _, scale, value) in self.entries.items():
            if row is not item:
                continue
            if column == 2 and row.text(2) in ("mm", "µm", "m", "µs", "s", "rad", "deg", "Hz", "MHz"):
                units = next(opts for opts in ({"m": 1., "mm": 1000., "µm": 1e6}, {"s": 1., "µs": 1e6},
                                               {"rad": 1., "deg": degrees(1.)}, {"Hz": 1., "MHz": 1e-6})
                             if row.text(2) in opts)
                u, ok = W.QInputDialog.getItem(self, "Display unit", row.text(0), list(units),
                                               list(units).index(row.text(2)), False)
                if ok:
                    old = row.text(1)
                    next_scale = units[u] * (scale / units[row.text(2)])
                    baseline = _text(value, next_scale)
                    try:
                        new = (baseline if old == self.entries[trail][1] else
                               _text(json.loads(old), next_scale/scale))
                    except ValueError:
                        return
                    row.setText(1, new)
                    row.setText(2, u)
                    self.entries[trail] = row, baseline, next_scale, value
            if column == 0 and trail[-1] == "control_points_m":
                try:
                    spline = self.candidate()
                    for k in trail[:-1]:
                        spline = getattr(spline, k) if isinstance(k, str) else spline[k]
                    if isinstance(spline, BSplineCurve) and len(spline.control_points_m[0]) == 2:
                        dialog = ControlPoints(self, spline, row.text(2), scale)
                        if dialog.exec():
                            row.setText(1, _text(dialog.result_value.control_points_m, scale))
                except Exception as exc:
                    W.QMessageBox.warning(self, "Curve", str(exc))
            elif column == 0 and isinstance(value, tuple) and value and all(
                    isinstance(x, (int, float)) or x is None for x in value):
                try:
                    cells = json.loads(row.text(1))
                    result = form(self, row.text(0)+" ("+row.text(2)+")",
                                  [(str(i+1), json.dumps(x)) for i, x in enumerate(cells)],
                                  lambda *raw: [json.loads(v) for v in raw])
                    if result:
                        row.setText(1, json.dumps(result))
                except ValueError as exc:
                    W.QMessageBox.warning(self, "Array", str(exc))
            return


class ControlPoints(W.QDialog):
    def __init__(self, parent, curve, unit="mm", scale=1000.):
        super().__init__(parent)
        self.setWindowTitle("Spline controls  /  drag a handle or edit the table")
        self.resize(800, 425)
        self.curve, self.drag = curve, None
        layout = W.QGridLayout(self)
        self.canvas = FigureCanvasQTAgg(Figure(layout="constrained"))
        self.axis = self.canvas.figure.subplots()
        self.table = W.QTableWidget(len(curve.control_points_m), 2)
        self.scale = scale
        self.labels = [f"{axis} ({unit})" for axis in "UV"]
        self.table.setHorizontalHeaderLabels(self.labels)
        self.table.setMaximumWidth(260)
        for i, pair in enumerate(curve.control_points_m):
            for j, x in enumerate(pair):
                self.table.setItem(i, j, W.QTableWidgetItem(str(scaled(x, scale))))
        self.table.cellChanged.connect(self.plot)
        layout.addWidget(self.canvas, 0, 0)
        layout.addWidget(self.table, 0, 1)
        layout.addWidget(buttons(self, self.value), 1, 0, 1, 2)
        self.canvas.mpl_connect("button_press_event", self.press)
        self.canvas.mpl_connect("motion_notify_event", self.move)
        self.canvas.mpl_connect("button_release_event", lambda e: setattr(self, "drag", None))
        self.plot()

    def value(self):
        return replace(self.curve, control_points_m=tuple(
            tuple(scaled(self.table.item(i, j).text(), 1./self.scale) for j in range(2))
            for i in range(self.table.rowCount())))

    def plot(self):
        try:
            curve = self.value()
        except ValueError:
            return
        self.axis.clear()
        self.axis.plot(*(curve.position_m(np.linspace(*curve.parameter_range, 300))*self.scale).T, color="#157c80")
        self.handles, = self.axis.plot(*(np.asarray(curve.control_points_m)*self.scale).T, "o--", color="#ce7339")
        self.axis.set(xlabel=self.labels[0], ylabel=self.labels[1])
        self.canvas.draw_idle()

    def press(self, event):
        hit, detail = self.handles.contains(event)
        if hit:
            self.drag = int(detail["ind"][0])

    def move(self, event):
        if self.drag is not None and event.inaxes is self.axis:
            for j, x in enumerate((event.xdata, event.ydata)):
                self.table.item(self.drag, j).setText(str(x))


def edit(parent, title, obj):
    dialog = W.QDialog(parent)
    dialog.resize(600, 510)
    dialog.setWindowTitle(title)
    layout = W.QVBoxLayout(dialog)
    entries = Inputs()
    entries.set_object(obj)
    layout.addWidget(entries)
    layout.addWidget(buttons(dialog, entries.candidate))
    return dialog.result_value if dialog.exec() else None
