"""Research forms. Edit one quantity once, and preserve SI values between views."""
from dataclasses import asdict, fields
from typing import get_args
import json

from PySide6 import QtCore as C, QtWidgets as W

from msdesign.application.conditions import GasSettings, Source, Plane, Replay, Study
from msdesign.application.coordinates import references
from msdesign.application import studies
from .editors import button, choice, display_scale, panel, quantity_label, scaled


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
    view.setDocumentMode(True)
    for title, page in pages:
        view.addTab(page, title)
    return view


_UNITS = {"v_m": "V/m", "m_s": "m/s", "a_m": "A/m", "m2": "m²", "u": "u", "s": "s", "ev": "eV",
          "v": "V", "pa": "Pa", "k": "K", "e": "e", "m": "m", "t": "T", "rad": "rad", "a": "A"}
_NAMES = {"duration_s": "Flight window (s)", "time_s": "Probe time (s)", "bounds_m": "Domain min / max (m)",
          "extent_m": "Full size XYZ (m)", "rows": "Birth table", "spread_ev": "Half spread (eV)",
          "seed": "Random seed", "kind": "Profile", "electric": "Electric field", "shape": "Distribution",
          "weight_kind": "Weight kind", "parameter": "Variable", "limit": "Evaluation limit",
          "minimum_transmission": "Minimum window transmission",
          "vary_aperture": "Allow different observation sizes",
          "surface": "PA surfaces", "steps_per_mfp": "Steps per free path", "hs1_program": "HS1 program",
          "exploration_mib": "Unmeasured native action (MiB)", "extra": "Additional axes",
          "tof_references": "TOF references (s, Th)", "objectives": "Other objectives",
          "follow_emitter": "Regenerate from installed emitter", "width_axis": "Width axis [X, Y, Z]",
          "mu_r": "Relative permeability", "r_m": "Inner / outer radius (m)", "z_m": "Z min / max (m)",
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
            self.help = note(help_text)
            self.box.addRow(self.help)
        defs = {f.name: f.type for f in fields(spec)} if not isinstance(spec, dict) else {k: type(v) for k,v in spec.items()}
        for name in (names or defs):
            kind = self.types[name] = defs[name]
            values = () if kind in (float | None, tuple | None) else get_args(kind)
            if values or name in ("parameter", "channel"):
                edit = choice([str(x) for x in values])
                edit.setEditable(not values)
                edit.currentTextChanged.connect(self.changed)
            elif kind is bool:
                edit = W.QCheckBox()
                edit.toggled.connect(self.changed)
            else:
                edit = W.QLineEdit()
                if kind in (float | None, tuple | None):
                    edit.setPlaceholderText("Auto")
                edit.textChanged.connect(self.changed)
            self.controls[name] = edit
            edit.setObjectName(name)
            row = edit
            if kind in (tuple, dict, list):
                edit.setMaxLength(2147483647)
                if name in ("extra", "constraints", "objectives", "tof_references"):
                    edit.setReadOnly(True)
                row = panel([edit, button("Edit…", lambda _, k=name: self.expand(k))])
            elif name in ("executable", "seed_iob", "bin_dir", "hs1_program", "path", "data_folder"):
                row = panel([edit, button("Browse…", lambda _, k=name: self.browse(k))])
            self.box.addRow(label(name), row)
        self.load(spec if isinstance(spec, dict) else asdict(spec()))

    def expand(self, key):
        edit = self.controls[key]
        try:
            value = json.loads(edit.text())
            if key in ("extra", "constraints", "objectives", "tof_references"):
                from .search import edit_rows
                result = edit_rows(self, key, value, self.controls["mode"].currentText(), self.baseline)
            elif isinstance(value, list):
                from .sequence import edit_sequence
                if key == "rotation" and not value:
                    value = [[1,0,0],[0,1,0],[0,0,1]]
                result = edit_sequence(self, key, value)
            elif key == "electric_map" and not value.keys()-{"path","frame","basis","translation_m","rotation"}:
                result = self.input_group("Electric field map", dict(path="", frame="lab", basis="",
                    translation_m=[0.,0.,0.], rotation=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]) | value)
            elif key == "accuracy":
                result = self.input_group("Mesh resolution", dict(overall_m=0., refinements=[]) | value)
                if result == dict(overall_m=0., refinements=[]):
                    result = {}
            elif key == "capture":
                result = self.input_group("IP capture and extraction", value or dict(
                    instance="", center_m=[0.,0.,0.], half_widths_m=[0.,0.,0.], times_s=[],
                    max_gap_s=0., delay_cycles=0., push_v=0., pull_v=0., shield_v=0.))
                if result is not None and not result["instance"]:
                    result = {}
            else:
                return self.advanced(key, json.dumps(value, indent=2))
            if result is not None:
                edit.setText(json.dumps(result, allow_nan=False))
        except ValueError:
            self.advanced(key, edit.text())

    def input_group(self, title, data):
        from .editors import buttons
        dialog = W.QDialog(self)
        dialog.setWindowTitle(title)
        form = Form(data, help_text="Set overall size to zero and remove all refinements to use automatic mesh level."
                    if "overall_m" in data else "")
        W.QVBoxLayout(dialog).addWidget(panel(scrolled(form), buttons(dialog, form.read)))
        dialog.resize(560, 460)
        return dialog.result_value if dialog.exec() else None

    def advanced(self, key, text):
        edit = self.controls[key]
        dialog = W.QDialog(self)
        dialog.setWindowTitle(label(key))
        dialog.resize(620, 410)
        block = W.QPlainTextEdit()
        block.setPlainText(text)
        ok = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        ok.rejected.connect(dialog.reject)
        ok.accepted.connect(dialog.accept)
        help_text = {"accuracy": "Overall mesh size (overall_m) and optional refinements in metres.",
                     "bindings": "A site is [instance, feature]. Use stations: [instance, fractions] or "
                                 "line: [start site, end site, count] instead of fixed probes. "
                                 "Axial faces: [[instance, plate, min or max], ...] in group order. "
                                 "Refinements: one pair of sites per box.",
                     "capture": "Use the IP capture example for a populated extraction schedule, or {} for a DC step."}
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
                    edit.setText("Auto" if v is None and self.types[name] in (float | None, tuple | None)
                                 else str(v) if isinstance(v, str) else json.dumps(v))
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
                elif kind in (float | None, tuple | None):
                    text = edit.text().strip()
                    if text.lower() in ("", "auto"):
                        values[key] = None
                    elif kind == (float | None):
                        values[key] = float(text)
                    else:
                        value = json.loads(text)
                        if not isinstance(value, list):
                            raise ValueError("Enter an array or Auto")
                        values[key] = tuple(value)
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
               "map": dict(path="", frame="lab", basis=""),
               "winding": dict(r_m=[.004,.006], z_m=[-.001,.001], turns=100, current_a=1.),
               "permanent": dict(r_m=[.004,.006], z_m=[.003,.005], remanence_t=.08, mu_r=1.05),
               "pole": dict(r_m=[.007,.009], z_m=[-.003,.005], mu_r=100.)}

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
                                           note("Edit currents in Electrical. Winding, permanent and pole use COMSOL "
                                                "magnetostatic around lab Z. Other sources use static superposition."), self.pages))

    def add(self, source):
        kind = source["kind"]
        params = self.presets[kind].copy()
        if "r_m" not in params:
            params.update(translation_m=[0.,0.,0.], rotation=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        if set(source)-params.keys()-{"kind"}:
            raise ValueError("Unknown magnetic source field")
        current = None
        if "current_a" in params:
            current = W.QLineEdit(str(source.get("current_a", params.pop("current_a"))))
            current.textChanged.connect(self.changed)
            self.table.addRow(f"{kind.title()} {len(self.items)+1} (A)", current)
        page = Form(params)
        page.load(params | source)
        page.implicit = {k:params[k] for k in ("translation_m","rotation") if k in params and k not in source}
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


class SearchForm(Form):
    """Keep the scientific key stable while showing the geometry editor's dimensions."""
    quantities = ("values", "lower", "upper", "start", "step", "resolution")

    def __init__(self):
        self.units, self.effects, self.baseline = {}, {}, {}
        super().__init__(studies.Search, help_text="Values and bounds use the displayed variable units. "
                         "Transmission counts weighted first arrivals. Final transmission needs resolved outcomes. "
                         "Local optimization is bounded and does not establish a global optimum.")
        combo = self.controls["parameter"]
        combo.lineEdit().setReadOnly(True)
        combo.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.currentTextChanged.connect(self.select)
        self.detail = note("")
        self.box.insertRow(self.box.getWidgetPosition(combo)[0]+1, self.detail)

    def describe(self, key):
        info = self.units.get(key, {})
        unit, factor = display_scale(info)
        if key not in self.baseline:
            return "Unavailable for these inputs. Choose an active variable."
        default = label(key.split(".")[-1].split("[")[0])
        quantity = quantity_label(info, default.split(" (")[0] if unit else default)
        value = scaled(self.baseline[key], factor)
        return f"{quantity} · {value:g} {unit}\n{self.effects.get(key, '')}".strip()

    def convert(self, data, *, to_display):
        _, factor = display_scale(self.units.get(data["parameter"], {}))
        scale = factor if to_display else 1./factor
        converted = {key: [scaled(x, scale) for x in value] if key == "values" else scaled(value, scale)
                     for key, value in data.items() if key in self.quantities}
        if "extra" in data:
            converted["extra"] = [axis | self.convert(axis, to_display=to_display) for axis in data["extra"]]
        return converted

    def load(self, data):
        super().load(data | self.convert(data, to_display=True))
        self.saved = {k: (self.controls[k].text(), data[k]) for k in (*self.quantities, "extra")}
        if hasattr(self, "detail"):
            self.detail.setText(self.describe(data["parameter"]))

    def read(self):
        data = super().read()
        for key, value in self.convert(data, to_display=False).items():
            initial, raw = self.saved[key]
            data[key] = raw if self.controls[key].text() == initial else value
        return data

    def select(self, key):
        if self.signalsBlocked() or key not in self.baseline:
            return
        # A change of physical variable must not reuse a range with unrelated units.
        x = self.baseline[key]
        initial = dict(values=[x], lower=x, upper=x, start=x, step=0., resolution=0.)
        with C.QSignalBlocker(self):
            for name, value in self.convert(dict(parameter=key, **initial), to_display=True).items():
                self.controls[name].setText(json.dumps(value))
                self.saved[name] = self.controls[name].text(), initial[name]
        self.detail.setText(self.describe(key))

    def refresh(self, design, drives, study, enabled):
        data = self.read()
        self.baseline = studies.parameters(design, drives, study)
        self.units = studies.units(design, drives, study)
        self.effects = studies.effects(design, drives, study)
        self.offer("parameter", self.baseline)
        self.load(data)
        self.metrics = studies.available_metrics(study)
        metric = self.controls["metric"]
        for i in range(metric.count()):
            metric.view().setRowHidden(i, metric.itemText(i) not in self.metrics)
        if not enabled and data["parameter"] not in self.baseline and self.baseline:
            combo = self.controls["parameter"]
            with C.QSignalBlocker(combo):
                combo.setCurrentText(next(iter(self.baseline)))
            self.select(combo.currentText())
        if not enabled and metric.currentText() not in self.metrics and self.metrics:
            with C.QSignalBlocker(metric):
                metric.setCurrentText(self.metrics[0])


class StudyForms(C.QObject):
    changed = C.Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.electric = Form(Study, ["electric","electric_v_m","axial_z_m","axial_groups","electric_map"],
                             "Use electrodes for a native electric field. Axial is an ideal parallel-plane reference. "
                             "Uniform and mapped fields do not apply electrode voltages.")
        self.magnets = MagneticSources()
        self.gas = Form(GasSettings, ["kind","species","mass_u","temperature_k","pressure_pa","velocity_m_s",
                                       "axis","knots_m","pressures_pa","velocities_m_s"],
                        "A supplied profile, not a flow solution. Use absolute pressure.")
        self.source = Form(Source, help_text="Table rows carry original IDs, weights, times, XYZ and velocities. "
                                            "For a disk, specify two equal diameters and zero thickness. "
                                            "Rotation about the centre is optional. Use [] for no rotation.")
        self.interactions = Form(GasSettings, ["cross_section_m2","seed","sample_group"],
                                 "Isotropic elastic collisions in the gas selected in Fields. Vacuum disables collisions. "
                                 "Supported solid walls absorb. Ideal grid faces allow passage.")
        self.solve = Form(Study, ["backend","action","time_s","duration_s","max_step_s","samples","bounds_m",
                                  "pitch_m","surface","convergence","deflection_m","mesh_level","field_step_s","particle_times_s","sample_atol_m",
                                  "recover_field","accuracy"],
                          "Reference uses ideal or supplied fields. SIMION and COMSOL need electrodes for motion. "
                          "COMSOL magnetostatic uses only axisymmetric sources. Set a cylindrical domain "
                          "from (−R, −R, z min) to (R, R, z max) with probes strictly in vacuum.")
        self.plane = Form(Plane, help_text="First directed crossing. Leave radius and half widths on Auto to "
                          "use the bound aperture, including its hole or rectangular edges. For an independent "
                          "window enter a radius and optional inner radius, or half widths [U,V] and a width axis.")
        self.replay = Form(Replay, help_text="Switch a DC input after the first directed arrival. For IP use Capture with "
                           "an empty channel. Replay the earliest maximum after inspecting the whole window.")
        self.probes = Form(Study, ["points_m"], "Probe positions in metres.")
        self.references = Form(Study, ["bindings"], "Bound positions and vectors use the selected local axes. "
            "Unbound inputs use lab axes except IP capture, which always uses IP axes. "
            "Changing a reference keeps the numbers and changes their meaning.")
        self.sites = {}
        for key, title in (("source","Source"), ("plane","Aperture"), ("gas","Gas"),
                           ("probes","Probes"), ("capture","IP capture")):
            combo = self.sites[key] = choice([])
            combo.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.activated.connect(lambda i, k=key: self.bind(k, self.sites[k].itemData(i)))
            self.references.box.addRow(title, combo)
        self.bounds = W.QCheckBox("Signed margins around geometry")
        self.bounds.clicked.connect(lambda checked: self.bind("bounds", json.dumps("geometry") if checked else None))
        self.references.box.addRow(self.bounds)
        self.references.box.addRow(note("Edit Bindings for path stations, lines, axial faces or refinement boxes. "
                                        "Keep fixed points and axial Z empty ([]) when generated."))
        self.hints = {k: (form.help, form.help.text()) for k, form in (
            ("source",self.source), ("plane",self.plane), ("gas",self.gas), ("probes",self.probes),
            ("capture",self.replay), ("bounds",self.solve), ("axial",self.electric))}
        self.search = SearchForm()
        self.enable = W.QCheckBox("Run as a parameter study")
        self.enable.toggled.connect(self.changed)
        self.fields = tabs(("Electric",scrolled(self.electric)),("Magnetic",self.magnets),("Gas && Flow",scrolled(self.gas)))
        self.sim = tabs(("Method", scrolled(self.solve)), ("Aperture", scrolled(self.plane)),
                        ("Probes",scrolled(self.probes)),("Replay",scrolled(self.replay)),
                        ("References", scrolled(self.references)))
        for form in self.all_forms():
            form.changed.connect(self.changed)
            if form is not self.magnets:
                for widget in form.controls.values():
                    if isinstance(widget, W.QComboBox):
                        widget.currentIndexChanged.connect(self.visibility)
        self.solve.controls["accuracy"].textChanged.connect(self.visibility)
        self.replay.controls["capture"].textChanged.connect(self.visibility)
        self.references.changed.connect(self.visibility)
        self.source.controls["origin"].textChanged.connect(self.visibility)
        self.visibility()

    def all_forms(self):
        return (self.electric,self.magnets,self.gas,self.source,self.interactions,self.solve,
                self.plane,self.replay,self.probes,self.references,self.search)

    def bind(self, key, value):
        links = self.references.read()["bindings"]
        if value is None:
            links.pop(key, None)
        else:
            links[key] = json.loads(value)
        self.references.controls["bindings"].setText(json.dumps(links))

    def set_lab_probes(self, points):
        links = self.references.read()["bindings"]
        for key in ("line", "stations", "probes"):
            links.pop(key, None)
        self.probes.load({"points_m": points})
        self.references.controls["bindings"].setText(json.dumps(links))
        self.visibility()

    def show_references(self, active):
        try:
            links = self.references.read()["bindings"] if active else {}
        except ValueError:
            for widget in (*self.sites.values(), self.bounds):
                widget.setEnabled(False)
            return
        generated = "line" in links or "stations" in links
        hints = {"capture": "IP axes.", "bounds": "Lab bounds."}
        try:
            owner = json.loads(self.replay.controls["capture"].text()).get("instance")
        except (ValueError, AttributeError):
            owner = None
        capture = self.sites["capture"]
        for i in range(1, capture.count()):
            capture.view().setRowHidden(i, json.loads(capture.itemData(i))[0] != owner)
        for key, combo in self.sites.items():
            auto = key == "probes" and generated
            combo.setEnabled(not auto and (key != "capture" or bool(owner) or key in links))
            combo.setPlaceholderText("Generated path" if auto else "Custom or missing site")
            if key in links:
                combo.setCurrentIndex(combo.findData(json.dumps(links[key])))
                hints[key] = "Relative to " + (combo.currentText() or json.dumps(links[key])) + "."
            else:
                combo.setCurrentIndex(-1 if auto else 0)
        self.bounds.setEnabled(True)
        self.bounds.setChecked("bounds" in links)
        if self.bounds.isChecked():
            hints["bounds"] = "Signed margins on the geometry envelope. Lower ≤ 0 and upper ≥ 0."
        if generated:
            hints["probes"] = "Generated from References. Clear fixed points with [] if present."
        faces = "axial" in links
        if faces:
            hints["axial"] = "Z positions follow plate faces. Clear fixed axial Z with [] if present."
        for key, (text, intro) in self.hints.items():
            text.setText(hints.get(key, "Lab axes.") + " " + intro)
        self.probes.show_fields(["points_m"], not generated or self.probes.controls["points_m"].text() != "[]")
        if faces and self.electric.controls["axial_z_m"].text() == "[]":
            self.electric.show_fields(["axial_z_m"], False)

    def visibility(self):
        e = self.electric.controls["electric"].currentText()
        for mode, keys in [("uniform",["electric_v_m"]),("axial",["axial_z_m","axial_groups"]),("map",["electric_map"])]:
            self.electric.show_fields(keys, e==mode)
        table = self.source.controls["shape"].currentText()=="table"
        try:
            emitter = self.references.read()["bindings"].get("emission")
        except ValueError:
            emitter = None
        self.source.show_fields(["rows"],table and not emitter)
        self.source.show_fields(["count","seed","birth_s"],not table or bool(emitter))
        self.source.show_fields(["weight","center_m","extent_m","energy_ev","spread_ev",
                                 "direction","half_angle_rad","pulse_s","rotation"],not table)
        self.source.show_fields(["state_kind","origin"],table)
        gas = self.gas.controls["kind"].currentText()
        self.gas.show_fields(["species","mass_u","temperature_k"], gas!="vacuum")
        self.gas.show_fields(["pressure_pa","velocity_m_s"],gas=="uniform")
        self.gas.show_fields(["axis","knots_m","pressures_pa","velocities_m_s"],gas in ("step","linear"))
        backend = self.solve.controls["backend"].currentText()
        action = self.solve.controls["action"].currentText()
        motion = action in ("trace", "replay")
        self.sim.setTabVisible(1, motion)
        geometry = action == "geometry"
        self.sim.setTabVisible(2, action not in ("voltages","geometry"))
        self.sim.setTabVisible(3, action == "replay")
        attached = action not in ("voltages", "magnetostatic","geometry")
        self.sim.setTabVisible(4, attached)
        self.show_references(attached)
        fixed = table and not emitter and self.source.controls["origin"].text().strip() != "{}"
        self.sites["source"].setEnabled(not (emitter or fixed) and self.bounds.isEnabled())
        self.source.controls["shape"].setEnabled(not emitter)
        if emitter:
            self.source.help.setText(f"Births follow {emitter}. Preview recalculates the installed surface and offset.")
        elif fixed:
            self.source.help.setText("Recorded births stay in their original laboratory frame.")
        self.solve.show_fields(["time_s"],action in ("voltages","field"))
        self.solve.show_fields(["duration_s"],motion or action == "voltages")
        self.solve.show_fields(["max_step_s"],motion)
        self.solve.show_fields(["bounds_m"],action not in ("voltages","geometry"))
        self.solve.show_fields(["pitch_m","surface","convergence","deflection_m"],not geometry and backend=="simion")
        electric = backend == "comsol" and action not in ("magnetostatic", "geometry")
        self.solve.show_fields(["mesh_level"],not geometry and backend=="comsol" and (not electric or
                               self.solve.controls["accuracy"].text().strip() in ("", "{}")))
        self.solve.show_fields(["field_step_s","recover_field"],electric and motion)
        self.solve.show_fields(["accuracy","sample_atol_m"],electric)
        self.solve.show_fields(["particle_times_s"],motion and backend!="reference")
        self.solve.show_fields(["samples"],backend=="reference" and action not in ("geometry","field"))
        if geometry:
            self.solve.help.setText("Local dimensions and solid clearance only. Enable a parameter study "
                                    "to compare multiple geometries.")
        self.solve.controls["backend"].setEnabled(not geometry)
        if geometry and backend != "reference" and not self.solve.signalsBlocked():
            self.solve.controls["backend"].setCurrentText("reference")
        optimize = self.search.controls["mode"].currentText()=="optimize"
        self.search.show_fields(["values"],not optimize)
        self.search.show_fields(["lower","upper","start","step","resolution"],optimize)
        self.search.show_fields(["vary_aperture","tof_references"],motion)
        self.search.show_fields(["minimum_transmission"],motion or self.search.controls[
            "minimum_transmission"].text() not in ("0", "0.0"))

    def load(self, study, search=None):
        data = asdict(study)
        for form in (self.electric,self.solve,self.probes,self.references):
            form.load(data)
        for form, name in ((self.source,"source"),(self.plane,"plane"),(self.gas,"gas"),
                           (self.interactions,"gas"),(self.replay,"replay")):
            form.load(data[name])
        self.magnets.load(study.magnet)
        self.search.load(asdict(search or studies.Search()))
        self.enable.setChecked(search is not None)
        self.visibility()

    def study(self, analysis):
        return Study(**self.electric.read(), **self.solve.read(), **self.probes.read(), **self.references.read(),
                     magnet=self.magnets.read(),
                     source=self.source.read(), gas=self.gas.read() | self.interactions.read(),
                     replay=self.replay.read(), plane=self.plane.read(), analysis=analysis)

    def choices(self, design, drives, study):
        sites = tuple(references(design))
        for key, combo in self.sites.items():
            combo.clear()
            combo.addItem("IP origin" if key=="capture" else "Laboratory")
            for part, feature in sites:
                title = ("Origin" if feature == "" else f"Path {feature:g}" if isinstance(feature, float)
                         else " / ".join(feature) if isinstance(feature, tuple) else feature)
                combo.addItem(f"{part} · {title}", json.dumps([part, feature]))
        self.visibility()
        self.search.refresh(design, drives, study, self.enable.isChecked())
        self.enable.setEnabled(bool(self.search.metrics) or self.enable.isChecked())
        self.search.setEnabled(bool(self.search.metrics))
        if drives:
            from msdesign.geometry.electrodes import physical_name
            self.replay.offer("channel",[physical_name(k) for k in drives.channels])
