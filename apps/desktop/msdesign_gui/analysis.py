"""Inspect completed reports. A row selection carries the original integer identity."""

import csv

import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

from msdesign.application import diagnostics
from msdesign.visualization import style
from .editors import axis_display, button, choice, numbers, panel, scaled


_FIELDS = {"potential_v": ("Potential", "V"), "electric_v_m": ("Electric field", "V/m"),
           "force_field_v_m": ("E used for force", "V/m"), "magnetic_t": ("Magnetic field", "T")}
_FORCE = "Force on test charge"
_TIME = "Time (µs)"
_ID = "Particle ID"
_METRICS = {"hits": "First directed arrivals", "transmission": "Window transmission (weighted)",
            "min_clearance_m": "Minimum solid clearance (m)", "peak_field_v_m": "Peak sampled |E| (V/m)",
            "mean_field_v_m": "Mean sampled |E| (V/m)", "potential_span_v": "Sampled potential span (V)",
            "peak_magnetic_t": "Peak sampled |B| (T)", "mean_magnetic_t": "Mean sampled |B| (T)",
            "final_transmission_upper": "Final transmission upper bound", "final_transmission": "Final transmission",
            "incidents": "Directed crossings (all visits)", "recorded_count": "Timer records (selected ticks)",
            "dead_losses": "Dead-time losses (full trace)"}


def _text(value):
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.9g}" if np.isfinite(value) else "—"
    return str(value)


def _retained_row(result):
    if "retained_index" in result:
        return result["retained_index"]
    # Single-objective reports before Pareto support kept the first tied winner.
    return result["best_indices"][0] if result.get("best_indices") and "objectives" not in result else None


def _report_label(result, label):
    row = _retained_row(result)
    if row is None:
        return label
    axes = (axis_display(k, result.get("search_quantities", {})) for k in result.get("search_parameters", ()))
    coordinates = ", ".join(f"{k}={_text(scaled(x, factor))}" for (k, factor), x in zip(
        axes, result.get("best_values") or ()))
    return f"{label} · row {row+1}  {coordinates}".strip()


class _Rows(C.QAbstractTableModel):
    """Reference recorded columns directly, including the full set behind the plotted preview."""
    def __init__(self, parent):
        super().__init__(parent)
        self.columns = {}

    def replace(self, columns):
        self.beginResetModel()
        self.columns = columns
        self.names = tuple(columns)
        self.endResetModel()

    def rowCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() or not self.columns else len(next(iter(self.columns.values())))

    def columnCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role):
        if index.isValid() and role in (C.Qt.DisplayRole, C.Qt.ToolTipRole):
            value = self.columns[self.names[index.column()]][index.row()]
            return _text(value) if role == C.Qt.DisplayRole else str(value)

    def headerData(self, section, orientation, role):
        if role in (C.Qt.DisplayRole, C.Qt.ToolTipRole):
            return self.names[section] if orientation == C.Qt.Horizontal else str(section+1)


def _xyz(values, stem="", unit="mm"):
    return {f"{stem}{axis} ({unit})": column for axis, column in zip("XYZ", values.T, strict=True)}


class ResultsPanel(W.QWidget):
    picked = C.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view, self.quantity = choice([]), choice([])
        self.snapshot = W.QSpinBox()
        self.snapshot.setPrefix("Frame ")
        self.snapshot.setMinimum(1)
        self.pid, self.charge, self.velocity = W.QLineEdit(), W.QLineEdit("1"), W.QLineEdit("0 0 0")
        self.pid.setPlaceholderText("All particle IDs")
        self.charge.setToolTip("Test charge in elementary charges")
        self.velocity.setToolTip("Test velocity X Y Z in m/s")
        self.force_inputs = panel([W.QLabel("Charge (e)"), self.charge, W.QLabel("Velocity (m/s)"),
                                   self.velocity, button("Evaluate", self.refresh)])
        self.info = W.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(C.Qt.PlainText)
        self.table = W.QTableView()
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setDefaultSectionSize(140)
        self.model = _Rows(self.table)
        self.table.setModel(self.model)
        self.table.clicked.connect(lambda index: self._select(index.row()))
        self.figure = style.figure()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(150, 95)
        self.canvas.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.canvas.mpl_connect("pick_event", self._point)
        self.toolbar = NavigationToolbar2QT(self.canvas, self, coordinates=False)
        self.x, self.y = choice([]), choice([])
        self.plotted = None
        self.graph = panel([W.QLabel("X"), self.x, W.QLabel("Y"), self.y, None, self.toolbar], self.canvas)
        split = W.QSplitter(C.Qt.Vertical)
        split.addWidget(self.graph)
        split.addWidget(self.table)
        split.setSizes([320, 200])
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(panel([self.view, self.quantity, self.snapshot, self.pid, button("Export CSV…", self._export)],
                               self.force_inputs, self.info))
        layout.addWidget(split, 1)
        self.view.currentTextChanged.connect(self.refresh)
        self.quantity.currentTextChanged.connect(self.refresh)
        self.snapshot.valueChanged.connect(self.refresh)
        self.pid.editingFinished.connect(self.refresh)
        self.pid.textChanged.connect(lambda text: None if text else self.refresh())
        self.pid.setClearButtonEnabled(True)
        self.x.currentTextChanged.connect(self._draw)
        self.y.currentTextChanged.connect(self._draw)
        self.set_result(None)

    def set_result(self, result, label=""):
        self.result = result or {}
        self.label = _report_label(self.result, label or "Current")
        self.plotted = None
        self.other, self.other_label = None, ""
        with C.QSignalBlocker(self.pid):
            self.pid.clear()
        pages = ["Overview"]
        if "candidates" in self.result:
            pages.append("Candidates")
        if "voltage_groups" in self.result:
            pages.append("Voltages")
        if "field_time_s" in self.result and len(self.result["field_time_s"]):
            pages.append("Probes")
        if "occupancy_time_s" in self.result:
            pages.append("Capture")
        if "preflight_hit_id" in self.result:
            pages.append("Preflight")
        if "birth_id" in self.result:
            pages.extend(("Births", "Trajectories", "Arrivals", "Crossings"))
            if "grid_id" in self.result:
                pages.append("Grid crossings")
            if "collision_id" in self.result:
                pages.append("Collisions")
            pages.append("End states")
        with C.QSignalBlocker(self.view), C.QSignalBlocker(self.quantity), C.QSignalBlocker(self.snapshot):
            self.view.clear()
            self.view.addItems(pages)
            self.quantity.clear()
            for key, (label, _) in _FIELDS.items():
                if key in self.result:
                    self.quantity.addItem(label, key)
            if any(k in self.result for k in ("electric_v_m", "magnetic_t", "force_field_v_m")):
                self.quantity.addItem(_FORCE, "force")
            if "flow_m_s" in self.result:
                self.quantity.addItem("Gas", "gas")
            self.snapshot.setMaximum(max(1, len(self.result.get("field_time_s", ()))))
            self.snapshot.setValue(1)
            if pages[1:] and (pages[1] in ("Candidates", "Voltages") or not self.result.get("metrics")):
                self.view.setCurrentIndex(1)
        self.refresh()

    def compare(self, other, label=""):
        self.other, self.other_label = other, _report_label(other, label or "Comparison")
        paired = self.view.findText("Paired arrivals")
        if paired >= 0 and "hit_id" not in other:
            self.view.removeItem(paired)
        if paired < 0 and "hit_id" in self.result and "hit_id" in other:
            self.view.addItem("Paired arrivals")
        self.view.setCurrentText("Overview")
        self.refresh()

    def select_particle(self, pid):
        self.pid.setText("" if pid is None else str(pid))
        self.refresh()

    def _export(self):
        if self.model.rowCount():
            path = W.QFileDialog.getSaveFileName(self, "Export displayed rows", "", "Table (*.csv)")[0]
            if path:
                try:
                    with open(path, "x", newline="", encoding="utf-8-sig") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(self.model.names)
                        writer.writerows(zip(*self.model.columns.values(), strict=True))
                    self.info.setText(f"Saved {path}")
                except (OSError, ValueError) as exc:
                    self.info.setText(str(exc))

    def _point(self, event):
        if hasattr(event.artist, "report_rows") and len(event.ind):
            row = int(event.artist.report_rows[event.ind[0]])
            self.table.selectRow(row)
            self.table.scrollTo(self.model.index(row, 0))
            self._select(row)

    def _select(self, row):
        if _ID in self.model.columns:
            self.picked.emit(int(self.model.columns[_ID][row]))

    def refresh(self):
        page = self.view.currentText()
        self.quantity.setVisible(page == "Probes")
        self.snapshot.setVisible(page == "Probes" and self.snapshot.maximum() > 1)
        self.force_inputs.setVisible(page == "Probes" and self.quantity.currentData() == "force")
        self.pid.setVisible(page not in ("Overview", "Candidates", "Probes", "Voltages", "Capture"))
        self.model.replace({})
        self.graph.hide()
        try:
            columns, axes, note = self._content(page)
            if _ID in columns and self.pid.text().strip():
                mask = columns[_ID] == int(self.pid.text())
                columns = {k: np.asarray(v)[mask] for k, v in columns.items()}
            self.model.replace(columns)
            self.table.horizontalHeader().setSectionResizeMode(
                W.QHeaderView.Stretch if page == "Overview" else W.QHeaderView.Interactive)
            if page == "Candidates":
                for i, name in enumerate(columns):
                    self.table.setColumnWidth(i, max(90, self.table.horizontalHeader().sectionSizeHint(i)))
            self.info.setText(f"{self.label}   ·   {note}")
            if axes and self.model.rowCount():
                numeric = [k for k, v in columns.items() if k != _ID and np.asarray(v).dtype.kind in "fiu"]
                view = (page, self.quantity.currentData())
                for combo, default in zip((self.x, self.y), axes, strict=True):
                    with C.QSignalBlocker(combo):
                        if view == self.plotted and combo.currentText() in numeric:
                            default = combo.currentText()
                        combo.clear()
                        combo.addItems(numeric)
                        combo.setCurrentText(default)
                self.plotted = view
                self.graph.show()
                self._draw()
        except (ValueError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
            self.info.setText(f"{self.label}   ·   Cannot display {page.lower()}. {exc}")

    def _content(self, page):
        r = self.result
        if page == "Overview":
            keys = list(r.get("metrics", {}))
            if self.other is not None:
                keys.extend(k for k in self.other.get("metrics", {}) if k not in keys)
            if "transmission" in keys and "final_transmission" not in keys:
                keys.insert(keys.index("transmission")+1, "final_transmission")

            def values(data):
                metrics = dict(data.get("metrics", {}))
                if "transmission" in metrics:
                    metrics.setdefault("final_transmission",
                                       "Pending" if "final_transmission_upper" in metrics else "Not reported")
                return [metrics.get(k) for k in keys]

            cols = {"Metric": [_METRICS.get(k, k.replace("_", " ")) for k in keys], f"A · {self.label}": values(r)}
            note = r.get("field_model", "") or r.get("method", "Open a completed report to inspect its records.")
            if self.other is not None:
                cols[f"B · {self.other_label}"] = values(self.other)
                note = "Independent results. Select paired arrivals or probes to check compatible records."
            return cols, None, note
        if page == "Voltages":
            if not len(r["voltage_groups"]):
                raise ValueError("No potential groups recorded")
            cols = {_TIME: r["voltage_time_s"]*1.e6}
            for name, values in zip(r["voltage_groups"], r["voltages_v"].T, strict=True):
                cols[f"{name} (V)"] = values
            return cols, (_TIME, f"{r['voltage_groups'][0]} (V)"), "Applied group voltages at recorded times"
        if page == "Candidates":
            rows, axes, metric = r["candidates"], r["search_parameters"], r["search_metric"]
            goals = r.get("objectives") or [dict(metric=metric, direction=r["search_direction"])]
            pareto = len(goals) > 1
            retained = _retained_row(r)
            best = set(r["best_indices"])
            labels = [axis_display(key, r.get("search_quantities", {})) for key in axes]
            cols = {key: [scaled(row["values"][i], factor) for row in rows]
                    for i, (key, factor) in enumerate(labels)}
            if r.get("baseline_aperture") is not None:
                def aperture(window):
                    outer, inner, half = window
                    return (f"{2*half[0]:g} × {2*half[1]:g}" if half is not None else
                            f"r {_text(inner)} to {_text(outer)}")
                cols["Observation size (m)"] = [aperture(row["aperture"]) for row in rows]
            cols["Eligible"] = [row["eligible"] for row in rows]
            cols["Pareto" if pareto else "Best"] = [i in best for i in range(len(rows))]
            cols["Retained"] = [i == retained for i in range(len(rows))]
            cols["Reused row"] = [None if row["reused_from"] is None else row["reused_from"]+1 for row in rows]
            limits = [f"transmission ≥ {_text(r['minimum_transmission'])}"] if r["minimum_transmission"] else []
            for rule in r["constraints"]:
                lo, hi = rule.get("lower"), rule.get("upper")
                limits.append((f"{_text(lo)} ≤ " if lo is not None else "") + rule["metric"]
                              + (f" ≤ {_text(hi)}" if hi is not None else ""))
            keys = [goal["metric"] for goal in goals] + [rule["metric"] for rule in r["constraints"]]
            keys.extend(k for row in rows for k in row["metrics"])
            for key in dict.fromkeys(keys):
                cols[key] = np.array([row["metrics"].get(key, np.nan) for row in rows])
            status = "No eligible row"
            if best:
                status = f"{len(best)} Pareto rows" if pareto else f"Best {_text(r['metrics'][metric])}"
                status += f"   ·   Retained row {retained+1}"
                if pareto:
                    status += " by objective order"
                elif len(best) > 1:
                    status += f"   ·   {len(best)} tied rows"
            label = r["search_reason"].replace("_", " ") + " · " + ", ".join(
                f"{g['direction']} {g['metric']}" for g in goals)
            markers = ["★ Pareto" if pareto else "★ best"] if best else []
            if False in cols["Eligible"]:
                markers.append("× ineligible")
            if pending := cols["Eligible"].count(None):
                if not best:
                    status = f"Eligibility unresolved ({pending})"
                else:
                    markers.append(f"+ unresolved ({pending})")
            if "transmission" in cols:
                limits.append("transmission = weighted in-window fraction")
            if "Observation size (m)" in cols:
                limits.append(f"Baseline window {aperture(r['baseline_aperture'])} m")
            limits.append("No error bounds applied")
            xy = (metric, goals[1]["metric"]) if pareto else (labels[0][0], metric)
            return cols, xy, " · ".join((label, status, *markers, *limits))
        if page == "Probes":
            return self._probes()
        if page in ("Capture", "Preflight"):
            note = (f"Retrospective replay   ·   Trigger {r['trigger_s']*1.e6:.9g} µs"
                    f"   ·   Available at {r['available_s']*1.e6:.9g} µs"
                    f"   ·   First action {r['effective_s']*1.e6:.9g} µs")
            if page == "Preflight":
                cols = {_ID: r["preflight_hit_id"], _TIME: r["preflight_hit_time_s"]*1.e6}
                return cols, None, note + f"\nDirected arrivals before replay {len(cols[_ID])}   ·   After replay {len(r['hit_id'])}"
            times = r["occupancy_time_s"]
            cols = {_TIME: times*1.e6, "Count": r["occupancy_count"], "Weight": r["occupancy_weight"],
                    "Peak": np.isin(times, r["peak_times_s"]), "Selected": times == r["trigger_s"]}
            note += (f"\n{len(r['peak_times_s'])} weight maxima   ·   {len(r['selected_ids'])} particles at earliest peak"
                     f"   ·   Weighted fraction {_text(diagnostics.capture_fraction(r))}"
                     f"   ·   Extraction {r['extraction_s']*1.e6:.9g} µs   ·   Replay arrivals {len(r['hit_id'])}")
            return cols, (_TIME, "Weight"), note
        if page == "Paired arrivals":
            m, delta = diagnostics.paired(r, self.other)
            groups = (("Both", m.common_ids), ("A only", m.only_left_ids),
                      ("B only", m.only_right_ids), ("Neither", m.neither_ids))
            ids = np.concatenate([items for _, items in groups])
            values = np.full(len(ids), np.nan)
            values[:len(delta)] = delta*1.e9
            cols = {_ID: ids, "Selection": [label for label, group in groups for _ in group],
                    "Row": np.arange(1, len(ids)+1), "B − A (ns)": values}
            note = "   ·   ".join(f"{label} {len(group)}" for label, group in groups)
            return cols, ("Row", "B − A (ns)"), f"B = {self.other_label}   ·   {note}"
        if page == "End states":
            return ({_ID: r["birth_id"], _TIME: r["end_time_s"]*1.e6, "Weight": r["weight"],
                     "Status": r["end_status"], "Stop": r["end_reason"], "Loss": r["end_loss"],
                     "Target": r["end_target"]}, None, "One terminal record per birth. A time cutoff is not a loss.")
        prefix = {"Births": "birth_", "Crossings": "event_", "Grid crossings": "grid_", "Trajectories": "",
                  "Arrivals": "hit_", "Collisions": "collision_"}[page]
        ids = r[prefix+"id" if prefix else "particle_id"]
        cols = {_ID: ids, _TIME: r[prefix+"time_s"]*1.e6}
        if page == "Grid crossings":
            cols.update(Grid=r["grid_name"], Group=r["grid_group"])
        if page in ("Crossings", "Grid crossings"):
            cols.update(Direction=r[prefix+"direction"], Visit=r[prefix+"crossing"])
        cols.update(_xyz(r[prefix+"position_m"]*1.e3))
        v = r.get(prefix+"velocity_m_s")
        if v is not None:
            cols.update(_xyz(v, "v", "m/s"))
            cols["Energy (eV)"] = diagnostics.energy_ev(r, v)
        axes = (_TIME, "Z (mm)")
        note = f"{len(ids):,} recorded rows, experiment coordinates"
        if page == "Births":
            cols["Weight"] = r["weight"]
            if "selected_ids" in r:
                cols["Captured"] = np.isin(ids, r["selected_ids"])
                note += "   ·   Captured at the selected preflight peak"
        if page in ("Crossings", "Grid crossings"):
            target = r["hit_surface"] if page == "Crossings" else "Ideal grids"
            note = f"{target}   ·   Visits counted per particle, surface and direction"
        if page == "Arrivals":
            note = f"{r['hit_surface']}   ·   First selected crossing"
            if len(ids):
                rays, times, weights = diagnostics.arrivals(r)
                cols["Weight"] = weights
                cols.update(zip(("u (mm)", "du/ds (×10⁻³)", "v (mm)", "dv/ds (×10⁻³)"),
                                rays.coordinates.T*1.e3, strict=True))
                axes = ("u (mm)", "du/ds (×10⁻³)")
                note += (f"   ·   σt {times.sigma[0]*1.e9:.5g} ns   ·   εu {rays.x.emittance_m*1.e6:.5g}"
                         f"   ·   εv {rays.y.emittance_m*1.e6:.5g} mm mrad")
        return cols, axes, note

    def _probes(self):
        r, key, i = self.result, self.quantity.currentData(), self.snapshot.value()-1
        cols = {"Probe": np.arange(1, len(r["points_m"])+1), **_xyz(r["points_m"]*1.e3)}
        note = f"Experiment time {r['field_time_s'][i]*1.e6:.8g} µs"
        if key == "gas":
            cols.update(_xyz(r["flow_m_s"], "Flow ", "m/s"))
            cols.update({"Density (m⁻³)": r["density_m3"], "Temperature (K)": r["temperature_k"]})
            return cols, ("Probe", "Density (m⁻³)"), note
        if key == "force":
            values = diagnostics.force(r, i, charge_e=float(self.charge.text()),
                                       velocity_m_s=numbers(self.velocity.text(), 3))
            unit = "N"
            fields = ["E"] if "force_field_v_m" in r or "electric_v_m" in r else []
            if "magnetic_t" in r:
                fields.append("B")
            note += "   ·   Test state using recorded " + " and ".join(fields)
        else:
            record = diagnostics.samples(r, key, i)
            cols["Status"] = record.status
            values, unit = record.values, _FIELDS[key][1]
        if values.ndim == 2:
            cols.update(_xyz(values, "", unit))
        else:
            cols["Potential (V)"] = values
        target = next(reversed(cols))
        if self.other is not None and key in _FIELDS:
            try:
                diff = diagnostics.probe_difference(r, self.other, key, i)
                cols[f"|B − A| ({unit})"] = diff.magnitude
                note += f"   ·   B = {self.other_label}   ·   RMS difference {_text(diff.rms)} {unit}"
            except (ValueError, KeyError) as exc:
                note += f"   ·   No comparison. {exc}"
        return cols, ("Probe", target), note

    def _draw(self):
        self.figure.clear()
        self.toolbar.update()
        x, y = self.x.currentText(), self.y.currentText()
        columns = self.model.columns
        if x not in columns or y not in columns:
            return
        ax = self.figure.subplots()
        count = self.model.rowCount()
        preview = min(count, 50000)
        rows = np.linspace(0, count-1, preview, dtype=int)
        rows = rows[np.isfinite(np.asarray(columns[x])[rows]) & np.isfinite(np.asarray(columns[y])[rows])]
        title = self.view.currentText() + (f"   ·   {len(rows):,} of {count:,} rows shown" if len(rows) < count else "")
        style.axes(ax, title=title, xlabel=x, ylabel=y)
        if not len(rows):
            ax.set_axis_off()
            ax.text(.5, .5, "No paired X and Y values to plot. Choose other axes.", ha="center", va="center")
            self.canvas.draw_idle()
            return
        ax.grid(color=style.GRID)
        ax.set_axisbelow(True)
        groups = [(rows, "o", style.TRACK)]
        if "Eligible" in columns:
            valid = np.asarray(columns["Eligible"], dtype=bool)[rows]
            best = np.asarray(columns.get("Pareto", columns.get("Best")))[rows]
            missing = np.array([columns["Eligible"][i] is None for i in rows])
            groups = [(rows[valid & ~best], "o", style.TRACK), (rows[~valid & ~missing], "x", style.CONFLICT),
                      (rows[missing], "+", style.TEXT), (rows[best], "*", style.SELECTED)]
        for indices, marker, color in groups:
            points = ax.scatter(np.asarray(columns[x])[indices], np.asarray(columns[y])[indices],
                                c=color, marker=marker, s=70 if marker == "*" else 18 if preview < 1000 else 5, picker=True)
            points.report_rows = indices
        self.canvas.draw_idle()
