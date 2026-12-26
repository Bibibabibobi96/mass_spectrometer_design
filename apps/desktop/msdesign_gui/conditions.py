"""Research forms. Edit one quantity once, and preserve SI values between views."""
from dataclasses import asdict, fields
from typing import get_args
import json

from PySide6 import QtCore as C, QtWidgets as W

from msdesign.application.conditions import GasSettings, Source, Plane, Replay, Study
from msdesign.application.studies import Search, parameters
from .editors import button, choice, panel


def note(text):
    label = W.QLabel(text)
    label.setWordWrap(True)
    label.setObjectName("note")
    label.setTextFormat(C.Qt.PlainText)
    return label


def scrolled(widget):
    view = W.QScrollArea()
    view.setWidgetResizable(True)
    view.setFrameShape(W.QFrame.NoFrame)
    view.setWidget(widget)
    return view


def tabs(*pages):
    view = W.QTabWidget()
    for title, page in pages:
        view.addTab(page, title)
    return view


_UNITS = {"v_m": "V/m", "m_s": "m/s", "a_m": "A/m", "m2": "m²", "u": "u", "s": "s", "ev": "eV",
          "v": "V", "pa": "Pa", "k": "K", "e": "e", "m": "m", "t": "T", "rad": "rad", "a": "A"}
_NAMES = {"duration_s": "Flight window (s)", "time_s": "Probe time (s)", "bounds_m": "Domain min / max (m)",
          "extent_m": "Full size XYZ (m)", "rows": "Birth table", "spread_ev": "Half spread (eV)",
          "seed": "Random seed", "kind": "Profile", "electric": "Electric field", "shape": "Distribution",
          "weight_kind": "Weight kind", "parameter": "Variable", "limit": "Evaluation limit",
          "surface": "PA surfaces", "steps_per_mfp": "Steps per free path", "hs1_program": "HS1 program",
          "exploration_mib": "Unmeasured native action (MiB)", "extra": "Additional axes",
          "seed_iob": "Seed workbench", "executable": "SIMION executable", "bin_dir": "COMSOL bin",
          "version": "COMSOL version", "pitch_m": "PA grid pitch (m)", "magnet": "Sources", "recover_field": "Recover field"}


def label(name):
    if name in _NAMES:
        return _NAMES[name]
    for suffix, symbol in _UNITS.items():
        if name.endswith("_" + suffix):
            return name[:-len(suffix)-1].replace("_", " ").capitalize() + f" ({symbol})"
    return name.replace("_", " ").capitalize()


class Form(W.QWidget):
    changed = C.Signal()

    def __init__(self, spec, names=None, help_text=""):
        super().__init__()
        self.box = W.QFormLayout(self)
        self.box.setFieldGrowthPolicy(W.QFormLayout.AllNonFixedFieldsGrow)
        self.box.setRowWrapPolicy(W.QFormLayout.WrapLongRows)
        self.controls = {}
        self.types = {}
        if help_text:
            self.box.addRow(note(help_text))
        defs = {f.name: f.type for f in fields(spec)} if not isinstance(spec, dict) else {k: type(v) for k,v in spec.items()}
        for name in (names or defs):
            kind = self.types[name] = defs[name]
            values = get_args(kind)
            if values or name in ("parameter", "channel"):
                edit = choice([str(x) for x in values])
                edit.setEditable(not values)
                edit.currentTextChanged.connect(self.changed)
            elif kind is bool:
                edit = W.QCheckBox()
                edit.toggled.connect(self.changed)
            else:
                edit = W.QLineEdit()
                edit.textChanged.connect(self.changed)
            self.controls[name] = edit
            edit.setObjectName(name)
            row = edit
            if kind in (tuple, dict, list):
                edit.setMaxLength(2147483647)
                row = panel([edit, button("Edit…", lambda _, k=name: self.expand(k))])
            elif name in ("executable", "seed_iob", "bin_dir", "hs1_program", "path", "data_folder"):
                row = panel([edit, button("Browse…", lambda _, k=name: self.browse(k))])
            self.box.addRow(label(name), row)
        self.load(spec if isinstance(spec, dict) else asdict(spec()))

    def expand(self, key):
        edit = self.controls[key]
        try:
            value = json.loads(edit.text())
            if isinstance(value, list) and key not in ("extra", "constraints"):
                from .sequence import edit_sequence
                result = edit_sequence(self, key, value)
                if result is not None:
                    edit.setText(json.dumps(result, allow_nan=False))
                return
            text = json.dumps(value, indent=2)
        except ValueError:
            text = edit.text()
        dialog = W.QDialog(self)
        dialog.setWindowTitle(label(key))
        dialog.resize(620, 410)
        block = W.QPlainTextEdit()
        block.setPlainText(text)
        ok = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        ok.rejected.connect(dialog.reject)
        ok.accepted.connect(dialog.accept)
        help_text = {"rows": "Each row: [ID, weight, time (s), x, y, z (m), vx, vy, vz (m/s)]",
                     "accuracy": "Overall mesh size (overall_m) and optional refinements in metres.",
                     "extra": 'Additional axes. Example: [{"parameter":"source.mass_u","values":[80,100]}]. '
                              'For optimization replace values with lower, upper, start, step and resolution.',
                     "constraints": 'Inclusive limits. Example: [{"metric":"rms_radius_m","upper":0.001}]',
                     "points_m": "One [x, y, z] point per row in metres."}
        W.QVBoxLayout(dialog).addWidget(panel(note(help_text.get(key, "Edit the complete value in SI units.")), block, ok))
        while dialog.exec():
            try:
                edit.setText(json.dumps(json.loads(block.toPlainText()), allow_nan=False))
                break
            except ValueError as exc:
                W.QMessageBox.warning(self, label(key), str(exc))

    def browse(self, key):
        value = (W.QFileDialog.getExistingDirectory(self, label(key)) if key in ("bin_dir", "data_folder")
                 else W.QFileDialog.getOpenFileName(self, label(key))[0])
        if value:
            self.controls[key].setText(value)

    def load(self, data):
        with C.QSignalBlocker(self):
            for name, edit in self.controls.items():
                v = data[name]
                if isinstance(edit, W.QCheckBox):
                    edit.setChecked(v)
                elif isinstance(edit, W.QComboBox):
                    edit.setCurrentText(str(v))
                    if edit.currentText() != str(v):
                        raise ValueError(f"Unknown {label(name)}: {v}")
                else:
                    edit.setText(str(v) if isinstance(v, str) else json.dumps(v))
                    edit.setCursorPosition(0)

    def read(self):
        values = {}
        for key, edit in self.controls.items():
            kind = self.types[key]
            try:
                if isinstance(edit, W.QComboBox):
                    selected = edit.currentText()
                    values[key] = next((x for x in get_args(kind) if str(x) == selected), selected)
                elif isinstance(edit, W.QCheckBox):
                    values[key] = edit.isChecked()
                elif kind in (tuple, dict, list):
                    value = json.loads(edit.text())
                    if not isinstance(value, dict if kind is dict else list):
                        raise ValueError("Incorrect data shape")
                    values[key] = value
                else:
                    values[key] = kind(edit.text().strip())
            except (ValueError, TypeError) as exc:
                edit.setFocus()
                raise ValueError(f"{label(key)}: {exc}") from exc
        return values

    def offer(self, key, values):
        edit = self.controls[key]
        with C.QSignalBlocker(edit):
            previous = edit.currentText()
            edit.clear()
            edit.addItems(list(values))
            edit.setCurrentText(previous)

    def show_fields(self, keys, visible):
        for key in keys:
            row = self.box.getWidgetPosition(self.controls[key])[0]
            if row < 0:
                row = self.box.getWidgetPosition(self.controls[key].parentWidget())[0]
            self.box.setRowVisible(row, visible)


class MagneticSources(W.QWidget):
    """The geometry of each source is separate from its electric current setting."""
    changed = C.Signal()
    presets = {"uniform": dict(magnetic_t=[0., 0., .1]), "coil": dict(radius_m=.01, turns=10, current_a=1.),
               "wire": dict(length_m=.01, current_a=1.), "sphere": dict(radius_m=.005, magnetization_a_m=1e5),
               "map": dict(path="", frame="lab", basis="")}

    def __init__(self):
        super().__init__()
        self.pages = W.QTabWidget()
        self.pages.setTabsClosable(True)
        self.pages.tabCloseRequested.connect(self.remove)
        self.currents = W.QWidget()
        self.table = W.QFormLayout(self.currents)
        self.items = []
        self.kind = choice(list(self.presets))
        W.QVBoxLayout(self).addWidget(panel([self.kind, button("Add source", lambda: self.add({"kind":self.kind.currentText()}))],
                                           note("Static superposition. Edit wire and coil currents in Electrical. "
                                                "Sources use local +Z with a rigid placement."), self.pages))

    def add(self, source):
        kind = source["kind"]
        params = dict(self.presets[kind], translation_m=[0.,0.,0.], rotation=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        if set(source)-params.keys()-{"kind"}:
            raise ValueError("Unknown magnetic source field")
        current = None
        if "current_a" in params:
            current = W.QLineEdit(str(source.get("current_a", params.pop("current_a"))))
            current.textChanged.connect(self.changed)
            self.table.addRow(f"{kind.title()} {len(self.items)+1} (A)", current)
        page = Form(params)
        page.load(params | source)
        page.implicit = {k:params[k] for k in ("translation_m","rotation") if k not in source}
        page.changed.connect(self.changed)
        self.pages.setCurrentIndex(self.pages.addTab(scrolled(page), kind.title()))
        self.items.append((kind, page, current))
        self.changed.emit()

    def remove(self, i):
        current = self.items.pop(i)[2]
        if current is not None:
            self.table.removeRow(current)
        for j,(kind,_,line) in enumerate(self.items):
            if line is not None:
                self.table.labelForField(line).setText(f"{kind.title()} {j+1} (A)")
        self.pages.widget(i).deleteLater()
        self.pages.removeTab(i)
        self.changed.emit()

    def load(self, entries):
        with C.QSignalBlocker(self):
            while self.items:
                self.remove(0)
            for source in entries:
                self.add(source)

    def read(self):
        sources = []
        for kind, page, current in self.items:
            data = {k:v for k,v in page.read().items() if page.implicit.get(k) != v}
            if current is not None:
                data["current_a"] = float(current.text())
            sources.append(dict(data, kind=kind))
        return tuple(sources)


class StudyForms(C.QObject):
    changed = C.Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.electric = Form(Study, ["electric","electric_v_m","axial_z_m","axial_groups","electric_map"],
                             "Use electrodes for a native field. Axial is an ideal parallel-plane reference. "
                             "Uniform and mapped fields do not apply electrode voltages.")
        self.magnets = MagneticSources()
        self.gas = Form(GasSettings, ["kind","species","mass_u","temperature_k","pressure_pa","velocity_m_s",
                                       "axis","knots_m","pressures_pa","velocities_m_s"],
                        "A supplied profile, not a flow solution. Use absolute pressure. Positions are in the lab frame.")
        self.source = Form(Source, help_text="Table rows carry original IDs, weights, times, XYZ and velocities. "
                                            "For a disk, specify two equal diameters and zero thickness.")
        self.interactions = Form(GasSettings, ["cross_section_m2","seed","sample_group"],
                                 "Isotropic elastic collisions in the gas selected in Fields. Vacuum disables collisions. "
                                 "Supported solid walls absorb. Ideal grid faces allow passage.")
        self.solve = Form(Study, ["backend","action","time_s","duration_s","max_step_s","samples","bounds_m",
                                  "pitch_m","surface","convergence","deflection_m","mesh_level","field_step_s","particle_times_s","sample_atol_m",
                                  "recover_field","accuracy"])
        self.plane = Form(Plane, help_text="First directed crossing of the circular aperture. Vectors use XYZ coordinates.")
        self.replay = Form(Replay, help_text="Switch a DC input after the first directed arrival. For IP use Capture with "
                           "an empty channel. Replay the earliest maximum after inspecting the whole window.")
        self.probes = Form(Study, ["points_m"], "Probe points in laboratory coordinates. Units are metres.")
        self.search = Form(Search, help_text="Variable values use the native units shown in the parameter name. "
                                            "Local optimization is bounded and does not establish a global optimum.")
        self.enable = W.QCheckBox("Run as a parameter study")
        self.enable.toggled.connect(self.changed)
        self.fields = tabs(("Electric",scrolled(self.electric)),("Magnetic",self.magnets),("Gas && Flow",scrolled(self.gas)))
        self.sim = tabs(("Method", scrolled(self.solve)), ("Aperture", scrolled(self.plane)),
                        ("Probes",scrolled(self.probes)),("Replay",scrolled(self.replay)))
        for form in self.all_forms():
            form.changed.connect(self.changed)
            if form is not self.magnets:
                for widget in form.controls.values():
                    if isinstance(widget, W.QComboBox):
                        widget.currentIndexChanged.connect(self.visibility)
        self.visibility()

    def all_forms(self):
        return (self.electric,self.magnets,self.gas,self.source,self.interactions,self.solve,
                self.plane,self.replay,self.probes,self.search)

    def visibility(self):
        e = self.electric.controls["electric"].currentText()
        for mode, keys in [("uniform",["electric_v_m"]),("axial",["axial_z_m","axial_groups"]),("map",["electric_map"])]:
            self.electric.show_fields(keys, e==mode)
        table = self.source.controls["shape"].currentText()=="table"
        self.source.show_fields(["rows"],table)
        self.source.show_fields(["count","weight","seed","center_m","extent_m","energy_ev","spread_ev",
                                 "direction","half_angle_rad","birth_s","pulse_s"],not table)
        self.source.show_fields(["state_kind","origin"],table)
        gas = self.gas.controls["kind"].currentText()
        self.gas.show_fields(["species","mass_u","temperature_k"], gas!="vacuum")
        self.gas.show_fields(["pressure_pa","velocity_m_s"],gas=="uniform")
        self.gas.show_fields(["axis","knots_m","pressures_pa","velocities_m_s"],gas in ("step","linear"))
        backend = self.solve.controls["backend"].currentText()
        self.solve.show_fields(["pitch_m","surface","convergence","deflection_m"],backend=="simion")
        self.solve.show_fields(["mesh_level","field_step_s","recover_field","accuracy","sample_atol_m"],backend=="comsol")
        self.solve.show_fields(["particle_times_s"],backend!="reference")
        self.solve.show_fields(["samples"],backend=="reference")
        optimize = self.search.controls["mode"].currentText()=="optimize"
        self.search.show_fields(["values"],not optimize)
        self.search.show_fields(["lower","upper","start","step","resolution"],optimize)

    def load(self, study, search=None):
        data = asdict(study)
        for form in (self.electric,self.solve,self.probes):
            form.load(data)
        for form, name in ((self.source,"source"),(self.plane,"plane"),(self.gas,"gas"),
                           (self.interactions,"gas"),(self.replay,"replay")):
            form.load(data[name])
        self.magnets.load(study.magnet)
        self.search.load(asdict(search or Search()))
        self.enable.setChecked(search is not None)
        self.visibility()

    def study(self, analysis):
        return Study(**self.electric.read(), **self.solve.read(), **self.probes.read(), magnet=self.magnets.read(),
                     source=self.source.read(), gas=self.gas.read() | self.interactions.read(),
                     replay=self.replay.read(), plane=self.plane.read(), analysis=analysis)

    def choices(self, design, drives, study):
        self.search.offer("parameter", parameters(design,drives,study))
        if drives:
            from msdesign.geometry.electrodes import physical_name
            self.replay.offer("channel",[physical_name(k) for k in drives.channels])
