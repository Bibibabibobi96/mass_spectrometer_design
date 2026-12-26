"""Edit an ordered set of study axes, Pareto objectives, limits or TOF reference pairs."""

from math import isfinite
from typing import get_args

from PySide6 import QtWidgets as W

from msdesign.application.studies import Metric
from .editors import button, buttons, choice, panel


def edit_rows(parent, key, values, mode, parameters):
    dialog = W.QDialog(parent)
    sweep = mode == "sweep"
    columns, title, hint = {
        "extra": (("parameter", "values") if sweep else
                  ("parameter", "lower", "upper", "start", "step", "resolution"),
                  "Additional axes", "Use the displayed units. Separate sweep values with commas."),
        "objectives": (("metric", "direction"), "Additional objectives",
                       "Sweeps retain all Pareto rows. The detailed report follows the primary objective, then row order."),
        "constraints": (("metric", "lower", "upper"), "Inclusive limits",
                        "Leave one side blank for a single limit. Missing evidence leaves the result unresolved."),
        "tof_references": (("Flight time (s)", "m/z (Th)"), "TOF calibration",
                           "Enter increasing apex pairs relative to the trigger. Use one calibrated branch valid for "
                           "every candidate. Resolving power requires an isolated pre-discriminator voltage peak."),
    }[key]
    dialog.setWindowTitle(title)
    hint = W.QLabel(hint)
    hint.setWordWrap(True)
    table = W.QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels([name.capitalize() if name.islower() and name.isalpha() else name
                                     for name in columns])
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    if key == "extra":
        table.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.Interactive)
        table.setColumnWidth(0, 285)
    options = dict(parameter=list(parameters), metric=getattr(parent, "metrics", get_args(Metric)),
                   direction=("min", "max"))

    def add(item=None):
        row = table.rowCount()
        table.insertRow(row)
        if key == "tof_references":
            item = dict(zip(columns, item or ()))
        for j, col in enumerate(columns):
            value = (item or {}).get(col)
            if col in options:
                box = choice(options[col])
                if value is not None:
                    if box.findText(value) < 0:
                        box.addItem(value)
                    box.setCurrentText(value)
                if col == "parameter":
                    detail = W.QLabel(parent.describe(box.currentText()))
                    detail.setWordWrap(True)
                    detail.setToolTip(detail.text())
                    def select(name, widget=box, message=detail):
                        message.setText(parent.describe(name))
                        message.setToolTip(message.text())
                        i = table.indexAt(widget.parentWidget().pos()).row()
                        for n in range(1, len(columns)):
                            table.item(i, n).setText("")
                    box.currentTextChanged.connect(select)
                    table.setCellWidget(row, j, panel(box, detail))
                else:
                    table.setCellWidget(row, j, box)
            else:
                text = "" if value is None else ", ".join(map(str, value)) if col == "values" else str(value)
                table.setItem(row, j, W.QTableWidgetItem(text))
        if key == "extra":
            table.setRowHeight(row, 95)
        table.setCurrentCell(row, 0)

    def remove():
        for i in sorted({index.row() for index in table.selectedIndexes()}, reverse=True):
            table.removeRow(i)

    def read():
        result = []
        for i in range(table.rowCount()):
            item = {}
            for j, col in enumerate(columns):
                if col in options:
                    widget = table.cellWidget(i, j)
                    item[col] = (widget.findChild(W.QComboBox) if col == "parameter" else widget).currentText()
                    if item[col] not in options[col]:
                        raise ValueError(f"Choose an available {col} for row {i+1}")
                    continue
                text = table.item(i, j).text().strip()
                if key == "constraints" and not text:
                    continue
                try:
                    nums = list(map(float, text.replace(",", " ").split())) if col == "values" else [float(text)]
                    if not nums or not all(map(isfinite, nums)):
                        raise ValueError
                except ValueError as exc:
                    table.setCurrentCell(i, j)
                    raise ValueError(f"Check {col} in row {i+1}") from exc
                item[col] = nums if col == "values" else nums[0]
            if key == "constraints" and len(item) == 1:
                raise ValueError(f"Enter a lower or upper limit in row {i+1}")
            if item.get("lower", -float("inf")) > item.get("upper", float("inf")):
                raise ValueError(f"Reversed limits in row {i+1}")
            result.append(list(item.values()) if key == "tof_references" else item)
        return result

    for item in values:
        add(item)
    actions = [button("Add row", lambda: add()), button("Remove rows", remove)]
    for action in actions:
        action.setAutoDefault(False)
    W.QVBoxLayout(dialog).addWidget(panel(hint, actions, table, buttons(dialog, read)))
    dialog.resize(840 if len(columns) > 3 else 600, 365)
    return dialog.result_value if dialog.exec() else None
