"""Inspect registered results and confirm one bounded maintenance action at a time."""

from pathlib import Path

from PySide6 import QtCore as C, QtWidgets as W

from msdesign.application import maintenance as data
from .editors import button


def _volumes(rows):
    return "\n".join(f"{v['path']}    Free {v['free']:,} B    Reserved {v['reserved']:,} B    "
                     f"Keep free {v['keep_free']:,} B    Additional peak {v['peak']:,} B    "
                     f"Shortfall {v['shortfall']:,} B" for v in rows)


def _preview(plan):
    lines = [f"Blocked · {s}" for s in plan.blockers]
    lines.extend((f"{plan.action.title()}    {plan.id}", str(plan.owner)))
    review = plan.review
    if plan.action in ("quarantine", "reinstate"):
        lines.append(f"{plan.scope['affected_bytes']:,} logical bytes    Moving files frees no space.")
        for impact in review.impacts if plan.action == "quarantine" else ():
            names = ", ".join(r.output for r in impact.results)
            lines.append(f"{names}    Independent sets {impact.before.independent} → {impact.after.independent}"
                         f"    Minimum {impact.minimum}")
        n = len(plan.changes)//2
        for original, held in zip(plan.changes[:n], plan.changes[n:]):
            lines.append(f"{held} → {original}" if plan.action == "reinstate" else f"{original} → {held}")
    else:
        if plan.action == "verify":
            lines.append(f"Read and verify all declared bytes in {review.archive.folder}")
            lines.extend(f"{m.path}    {m.status}" for m in review.members)
            review = review.archive
        else:
            lines.extend((f"Content {plan.scope['content_bytes']:,} B    Required {plan.scope['bytes']:,} B",
                          _volumes(plan.volumes), str(plan.changes[0])))
            lines.extend(f"{f.path} → {name}" for name, f in review.files.items())
        for purpose, use in review.uses.items():
            lines.append(f"{purpose}    " + ", ".join(use["requires"]))
            for key in ("conditions", "external", "unresolved"):
                if use.get(key):
                    lines.append(f"{key.title()}    " + ", ".join(use[key]))
    return "\n".join(lines)


class DataManagement(W.QDialog):
    progress = C.Signal(object)

    def __init__(self, parent, root):
        super().__init__(parent)
        self.setWindowTitle("Data management")
        self.resize(890, 620)
        self.root = Path(root).resolve()
        self.plan = self.active = None
        self.progress.connect(self._progress)
        layout = W.QVBoxLayout(self)
        self.capacity = W.QLabel()
        self.capacity.setWordWrap(True)
        layout.addWidget(self.capacity)
        self.controls = W.QWidget()
        layout.addWidget(self.controls)
        self.form = W.QFormLayout(self.controls)
        self.owner, self.action = W.QComboBox(), W.QComboBox()
        for title, name in (("Archive selected products", "archive"), ("Verify archive content", "verify"),
                            ("Restore all declared uses to a new folder", "restore"),
                            ("Quarantine selected products", "quarantine"), ("Undo quarantine", "reinstate")):
            self.action.addItem(title, name)
        row = W.QHBoxLayout()
        row.addWidget(self.owner, 1)
        row.addWidget(button("Refresh", self._load))
        row.addWidget(button("Set up recovery…", self._setup))
        self.form.addRow("Job or receipt owner", row)
        self.form.addRow("Operation", self.action)
        self.products = W.QListWidget()
        self.products.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.products.setMaximumHeight(125)
        self.form.addRow("Registered products", self.products)
        self.previous = W.QComboBox()
        self.form.addRow("Quarantine operation", self.previous)
        self.archive, self.target = W.QLineEdit(), W.QLineEdit(str(self.root))
        for label, box in (("Archive folder", self.archive), ("Destination data root", self.target)):
            row = W.QHBoxLayout()
            row.addWidget(box)
            row.addWidget(button("Browse…", lambda checked=False, b=box: self._browse(b)))
            if box is self.target:
                row.addWidget(button("Initialize empty folder…", self._initialize))
            self.form.addRow(label, row)
            box.textChanged.connect(self._invalidate)
        self.details = W.QPlainTextEdit(readOnly=True)
        layout.addWidget(self.details, 1)
        self.phase = W.QLabel()
        layout.addWidget(self.phase)
        row = W.QHBoxLayout()
        layout.addLayout(row)
        self.review = button("Preview", self._prepare)
        self.run = button("Confirm operation…", self._run)
        self.stop = button("Withdraw approval", self._withdraw)
        self.stop.setEnabled(False)
        self.close_button = button("Close", self.reject)
        for b in (self.review, self.run, self.stop, self.close_button):
            row.addWidget(b)
        self.review.setDefault(True)
        self.owner.currentIndexChanged.connect(self._inventory)
        self.action.currentIndexChanged.connect(self._mode)
        self.products.itemSelectionChanged.connect(self._invalidate)
        self.previous.currentIndexChanged.connect(self._invalidate)
        self._load()

    def _load(self):
        old = self.owner.currentData()
        with C.QSignalBlocker(self.owner):
            self.owner.clear()
            try:
                for label, owner in data.owners(self.root):
                    self.owner.addItem(label, str(owner))
                self.owner.setCurrentIndex(max(0, self.owner.findData(old)))
            except Exception as error:
                self.details.setPlainText(str(error))
        self._inventory()

    def _inventory(self):
        self.products.clear()
        self.previous.clear()
        self.records = ()
        owner = self.owner.currentData()
        self._mode()
        try:
            self.capacity.setText(_volumes(data.capacity(self.root)))
            if not owner:
                self.details.setPlainText(f"No registered jobs in {self.root}. Use Set up recovery to open an archive.")
                return
            owner = Path(owner)
            if owner.name == "archive-recovery":
                self.action.setCurrentIndex(self.action.findData("verify"))
                return
            self.records, state = data.job_inventory(owner)
            for record in self.records:
                flags = ", ".join(dict.fromkeys(f.status for f in record.files))
                self.products.addItem(f"{record.method}    {record.producer}    {record.selection.output}"
                                      f"    {len(record.files)} files    {flags}")
            self.previous.addItems(list(dict.fromkeys(f.withdrawal for r in self.records for f in r.files
                                                      if f.status == "quarantined" and f.withdrawal)))
            self.products.setCurrentRow(0)
            size = state.occupied
            self.details.setPlainText(f"Registered results and related copies    {size.verified_bytes:,} verified B"
                                      f"    {size.quarantined_bytes:,} quarantined B    {len(size.unresolved)} unresolved"
                                      + "\n" + "\n".join(f"{f.status}    {f.path}" for r in self.records for f in r.files))
        except Exception as error:
            self.details.setPlainText(str(error))

    def _mode(self):
        action = self.action.currentData()
        self.form.setRowVisible(self.products, action in ("archive", "quarantine"))
        self.form.setRowVisible(self.previous, action == "reinstate")
        self.form.setRowVisible(self.form.rowCount()-2, action in ("verify", "restore"))
        self.form.setRowVisible(self.form.rowCount()-1, action in ("archive", "restore"))
        self._invalidate()

    def _invalidate(self):
        self.plan = None
        self.run.setEnabled(False)
        self.phase.setText("Preview the current selection before confirming.")
        self.details.clear()

    def _browse(self, box):
        path = W.QFileDialog.getExistingDirectory(self, "Choose folder", box.text() or str(self.root))
        if path:
            box.setText(path)

    def _confirm(self, message):
        return W.QMessageBox.question(self, self.windowTitle(), message, W.QMessageBox.Yes | W.QMessageBox.No,
                                      W.QMessageBox.No) == W.QMessageBox.Yes

    def _initialize(self):
        path = W.QFileDialog.getExistingDirectory(self, "Choose empty destination outside the workspace")
        if path and self._confirm(f"Initialize a managed data root in {path}?"):
            try:
                self.target.setText(str(data.ensure_root(path).path))
            except Exception as error:
                W.QMessageBox.warning(self, "Destination", str(error))

    def _setup(self):
        if self._confirm(f"Initialize the local archive recovery index in {self.root}?"):
            try:
                owner = data.recovery_owner(self.root)
                self._load()
                self.owner.setCurrentIndex(self.owner.findData(str(owner)))
            except Exception as error:
                W.QMessageBox.warning(self, "Recovery workspace", str(error))

    def _prepare(self):
        self._invalidate()
        try:
            owner = self.owner.currentData()
            if not owner:
                raise ValueError("Select a job or set up recovery first.")
            action = self.action.currentData()
            records = tuple(self.records[i.row()] for i in self.products.selectedIndexes())
            plan = data.plan_for(action, Path(owner), records=records, operation=self.previous.currentText(),
                                 archive=self.archive.text(), destination=self.root if action == "quarantine"
                                 else self.target.text())
            self.details.setPlainText(_preview(plan))
            self.plan = plan
            self.run.setEnabled(not plan.blockers)
            self.phase.setText("Blocked" if plan.blockers else "Review the affected files above.")
        except Exception as error:
            self.details.setPlainText(str(error))

    def _run(self):
        plan = self.plan
        if not plan or plan.blockers or not self._confirm(f"{self.action.currentText()}?\n{plan.owner}\n{plan.id}"):
            return
        self.plan = None
        self.active = {plan.key: data.approval(plan)}
        for widget in (self.controls, self.review, self.run, self.close_button):
            widget.setEnabled(False)
        self.stop.setEnabled(True)
        self.phase.setText("Starting…")
        self.parent().submit(lambda: data.execute(plan, self.active.get, self.progress.emit), self._done)

    def _progress(self, step):
        if self.active:
            self.phase.setText(f"{step.status}   {step.path}" if hasattr(step, "status") else
                               f"{step['phase']}   {step.get('member') or ''}   {step.get('bytes', '')}")

    def _withdraw(self):
        self.active.clear()
        self.stop.setEnabled(False)
        self.phase.setText("Approval withdrawn. Waiting for the next safe stop…")

    def _done(self, receipt, error):
        self.active = None
        self.stop.setEnabled(False)
        for widget in (self.controls, self.review, self.close_button):
            widget.setEnabled(True)
        if error:
            self.phase.setText("Stopped. Inspect the operation before continuing.")
            self.details.appendPlainText(error)
            return
        self._load()
        facts = receipt["result"]
        if receipt["action"] == "archive":
            self.archive.setText(facts["folder"])
        self.phase.setText(f"{receipt['state']}    {receipt['id']}")
        self.details.setPlainText("\n".join(f"{k}    {v}" for k, v in facts.items() if k != "restored"))

    def reject(self):
        if self.active is None:
            super().reject()
