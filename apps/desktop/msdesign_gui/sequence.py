"""Editable SI columns for flat study inputs. Keep drafts local until accepted."""

import numpy as np
from PySide6 import QtGui as G, QtWidgets as W

from msdesign.geometry.extent import Extent
from msdesign.geometry.placement import Placement, unit_vector
from .editors import button, buttons, panel


_VECTOR = {"center_m": "m", "extent_m": "m", "translation_m": "m", "velocity_m_s": "m/s",
           "half_widths_m": "m", "electric_v_m": "V/m", "magnetic_t": "T", "direction": "unit", "normal": "unit"}
_COLUMN = {"knots_m": "Position (m)", "pressures_pa": "Pressure (Pa)", "times_s": "Time (s)",
           "r_m": "Radius (m)", "z_m": "Z (m)", "shape": "XYZ node count", "axial_z_m": "Z (m)",
           "axial_groups": "Installed group", "particle_times_s": "Time (s)", "values": "Parameter value"}
_XYZ = ["X (m)", "Y (m)", "Z (m)"]
_VELOCITY = ["Vx (m/s)", "Vy (m/s)", "Vz (m/s)"]
_TABLE = {"rows": ["Particle ID", "Weight", "Time (s)", *_XYZ, *_VELOCITY],
          "points_m": _XYZ, "bounds_m": _XYZ, "velocities_m_s": _VELOCITY,
          "rotation": ["Local X", "Local Y", "Local Z"],
          "refinements": ["Owner", "Feature", *["Min "+s for s in _XYZ], *["Max "+s for s in _XYZ], "Size (m)"]}


def edit_sequence(parent, key, value):
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("Birth table" if key == "rows" else key.split("_")[0].capitalize())
    if key == "refinements":
        value = [[*owner, *lo, *hi, size] for owner, (lo, hi), size in value]
    if key in _VECTOR:
        headers = [f"{axis} ({_VECTOR[key]})" for axis in "XYZ"]
        value = [value]
    elif key in _COLUMN:
        headers = [_COLUMN[key]]
        value = [[x] for x in value]
    else:
        headers = _TABLE[key]
    fixed = {"bounds_m": ["Min", "Max"], "rotation": ["X", "Y", "Z"], "r_m": ["Inner", "Outer"],
             "z_m": ["Min", "Max"], "shape": ["X", "Y", "Z"]}.get(key, [""] if key in _VECTOR else [])
    table = W.QTableWidget(len(fixed), len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    if key == "rows":
        table.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.Fixed)
        table.setColumnWidth(0, table.fontMetrics().horizontalAdvance("-9223372036854775808")+20)
    table.verticalHeader().setVisible(key not in _VECTOR)
    if fixed:
        table.setVerticalHeaderLabels(fixed)

    def fill(rows):
        if (fixed and len(rows) != len(fixed)) or any(
                not isinstance(r, (list, tuple)) or len(r) != len(headers) for r in rows):
            size = f"{len(fixed)} × " if fixed else ""
            W.QMessageBox.warning(dialog, "Check shape", f"Expected {size}{len(headers)} columns.")
            return
        table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, x in enumerate(row):
                table.setItem(i, j, W.QTableWidgetItem(str(x)))

    def paste():
        lines = [s for s in W.QApplication.clipboard().text().splitlines() if s.strip()]
        if not lines:
            return
        if key == "axial_groups":
            fill([[s] for s in lines])
        else:
            rows = [s.split("\t") if "\t" in s else s.split(",") if "," in s else s.split() for s in lines]
            fill([[x] for x in rows[0]] if key in _COLUMN and len(rows) == 1 else rows)

    def add():
        table.insertRow(table.rowCount())
        table.setCurrentCell(table.rowCount()-1, 0)
        table.setFocus()

    def remove():
        for i in sorted({idx.row() for idx in table.selectedIndexes()}, reverse=True):
            table.removeRow(i)

    def read():
        rows = []
        for i in range(table.rowCount()):
            row = []
            for j, header in enumerate(headers):
                item = table.item(i, j)
                text = item.text().strip() if item else ""
                try:
                    if key == "axial_groups" or key == "refinements" and j < 2:
                        if not text:
                            raise ValueError("Enter a nonempty name")
                        row.append(item.text())
                    elif key == "rows" and j == 0:
                        row.append(np.int64(text).item())
                    else:
                        number = float(text)
                        if not np.isfinite(number):
                            raise ValueError("Enter a finite value")
                        row.append(int(text) if key == "shape" else number)
                except (ValueError, OverflowError) as exc:
                    table.setCurrentCell(i, j)
                    raise ValueError(f"Row {i+1}, {header}. {exc}") from exc
            rows.append(row)
        if key == "refinements":
            return [[r[:2], [r[2:5], r[5:8]], r[8]] for r in rows]
        if key == "bounds_m":
            Extent(*rows)
        if key == "rotation":
            Placement(rotation=rows)
        if key in ("normal", "direction"):
            unit_vector(rows[0])
        if key == "rows" and len({r[0] for r in rows}) != len(rows):
            raise ValueError("Particle IDs must be unique")
        if key in ("points_m", "rows") and not rows:
            raise ValueError("Enter at least one row")
        if key in _COLUMN:
            return [r[0] for r in rows]
        return rows[0] if key in _VECTOR else rows

    fill(value)
    actions = [button("Paste to replace", paste)]
    G.QShortcut(G.QKeySequence.Paste, table, activated=paste)
    if not fixed:
        actions += [button("Add row", add), button("Remove rows", remove)]
    for action in actions:
        action.setAutoDefault(False)
    W.QVBoxLayout(dialog).addWidget(panel(actions, table, buttons(dialog, read)))
    table.setFocus()
    dialog.resize(max(460, 120*len(headers)), 145+35*len(fixed) if fixed else 410)
    return dialog.result_value if dialog.exec() else None
