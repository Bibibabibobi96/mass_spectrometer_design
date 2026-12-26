"""Independent voltage and spectrum workspaces. Only explicit actions process records."""

from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

from PySide6 import QtCore as C, QtWidgets as W
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

from msdesign.application import diagnostics, signals
from msdesign.visualization import style
from msdesign.visualization.plots.series import spectrum
from .conditions import note, scrolled
from .editors import button, choice, panel, scaled


def _line(text=""):
    edit = W.QLineEdit()
    edit.setPlaceholderText(text)
    edit.setClearButtonEnabled(True)
    return edit


class _RecordPanel(W.QWidget):
    changed = C.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = style.figure()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(170, 120)
        self.canvas.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self, coordinates=False)
        self.status, self.origin = note(""), note("")
        self.status.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.origin.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        self.data = None
        self.current = None

    def _layout(self, controls, *actions):
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        split = W.QSplitter()
        split.addWidget(scrolled(controls))
        split.addWidget(panel(*actions, self.origin, self.canvas, self.toolbar, self.status))
        split.setChildrenCollapsible(False)
        split.setStretchFactor(1, 1)
        split.setSizes([290, 500])
        outer.addWidget(split)

    def _action(self, text, callback):
        def invoke():
            try:
                callback()
            except Exception as error:
                self.status.setText(f"{text} failed. {error}")
        return button(text, invoke)

    def _plot(self, profile, title, *, overlay=None, relative=False):
        displayed = signals.relative(profile) if relative else profile
        self.figure.clear()
        self.toolbar.update()
        self.current = profile
        self.status.clear()
        if profile is None:
            self.origin.setText(title)
            self.origin.setToolTip("")
        else:
            xlabel, factor = signals.display_axis(profile)
            ax = self.figure.subplots()
            self.axes = ax
            self.plot_title = title
            ylabel = "Fraction of base peak" if relative else f"{profile.measure.capitalize()} ({profile.unit})"
            style.axes(ax, title=title, xlabel=xlabel, ylabel=ylabel)
            ax.grid(axis="y", color=style.GRID)

            def draw(trace, label, color, linestyle):
                if trace.unit == "code" and len(trace.flags) == 1 and trace.flags[0][0] == "clipped":
                    ax.plot(trace.x*factor, trace.values, color=color, linestyle=linestyle,
                            label=f"{label} (× clipped)", marker="x", markevery=trace.flags[0][1].tolist(),
                            markeredgecolor=style.CONFLICT)
                else:
                    spectrum(ax, trace, label=label, factor=factor, color=color, linestyle=linestyle)

            draw(displayed, "Current", style.TRACK, "-")
            if overlay is not None:
                other, name = overlay
                draw(other, name, style.CONFLICT, "--")
            if overlay is not None or profile.flags:
                ax.legend(fontsize=8)
            row = self.data.get("retained_index", self.data["signal_info"].get("candidate_index")) if self.data else None
            sources = {item.source for item in profile.origins}
            source = f"Source  {next(iter(sources))}" if len(sources) == 1 else f"{len(sources)} sources"
            self.origin.setText(f"{source}   ·   {signals.summary(profile)}" +
                                (f"   ·   Candidate {row+1}" if row is not None else ""))
            self.origin.setToolTip("\n".join((*map(str, profile.origins), *profile.processing)))
        self.canvas.draw_idle()

    def _overlay(self, other, label, *, relative=False):
        current = self.current
        if current is None:
            raise ValueError("Open a measurement first")
        if current.axis[:2] != other.axis[:2]:
            raise ValueError("Choose a record with the same horizontal axis and units")
        if relative:
            other = signals.relative(other)
        elif (current.unit, current.measure) != (other.unit, other.measure):
            raise ValueError("Choose matching signal units and measure, or compare by base peak in Spectra")
        self._plot(current, self.plot_title, overlay=(other, label), relative=relative)
        self.status.setText("Visual comparison only. Measurement and export use the original current record.")


class DetectionPanel(_RecordPanel):
    recorded = C.Signal(object)
    _modes = ("off", "counts", "expectation", "adc")
    _response = (
        ("delay_s", "Delay (ns)", 1.e-9), ("charge_c", "Charge per pulse (fC)", 1.e-15),
        ("efficiency", "Mean efficiency (0–1)", 1.), ("gain_v_c", "Peak gain (V/pC)", 1.e12),
        ("rise_s", "Rise constant (ns)", 1.e-9), ("decay_s", "Decay constant (ns)", 1.e-9),
        ("support_s", "Pulse duration (ns)", 1.e-9))
    _readout = (
        ("sample_s", "Sample step / max gap (ns)", 1.e-9), ("threshold_v", "Threshold (mV)", 1.e-3),
        ("reset_v", "Reset (mV)", 1.e-3), ("dead_s", "Dead time (ns)", 1.e-9),
        ("tick_s", "Timer period (ns)", 1.e-9), ("trigger_s", "Trigger (µs)", 1.e-6),
        ("first_tick", "First tick", None), ("stop_tick", "Stop tick (excluded)", None))
    _adc = (("lower_v", "Lower bound (V)", 1.), ("upper_v", "Upper bound (V)", 1.),
            ("bits", "ADC bits", None), ("aperture_s", "Aperture (ns)", 1.e-9))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = choice(["Off", "Individual pulses + timer", "Linear expectation", "Individual pulses + ADC"])
        self.channel = _line("Channel name")
        self.extending = W.QCheckBox("Extend dead time on busy edges")
        self.fields = {}
        self.mode.currentIndexChanged.connect(self._mode)
        self.channel.textChanged.connect(self.changed)
        self.extending.toggled.connect(self.changed)
        tabs = W.QTabWidget()
        for name, rows in (("Response", self._response), ("Readout", self._readout), ("ADC", self._adc)):
            page = W.QWidget()
            form = W.QFormLayout(page)
            form.setRowWrapPolicy(W.QFormLayout.WrapLongRows)
            if rows is self._response:
                form.addRow("Output", self.channel)
            for key, label, scale in rows:
                field = self.fields[key] = _line("Auto" if scale is None else "")
                field.textChanged.connect(self.changed)
                form.addRow(label, field)
            if rows is self._readout:
                form.addRow(self.extending)
                form.addRow(note("The timer starts ready. Threshold above reset selects rising edges. "
                                   "Earlier pulses can block events in the selected window."))
            elif rows is self._adc:
                form.addRow(note("Use the Readout clock and tick window. A zero aperture takes point samples. "
                                 "Raw codes alone cannot establish clipping."))
            else:
                form.addRow(note("One independent channel. Every directed crossing of the study plane "
                                   "contributes a finite double exponential. All modes require count weights."))
            tabs.addTab(page, name)
        self.build = self._action("Build from crossings", self.from_crossings)
        self.replay = self._action("Reprocess full voltage", self.reprocess)
        self.replay.setToolTip("Apply Readout to the original voltage. Response edits require Build from crossings.")
        actions = W.QWidget()
        row = W.QFormLayout(actions)
        row.setContentsMargins(0, 0, 0, 0)
        row.setRowWrapPolicy(W.QFormLayout.WrapLongRows)
        row.addRow(self.build, self.replay)
        self.pending = note("")
        self.pending.setObjectName("heading")
        self.pending.setToolTip("Pending edits leave the displayed acquisition and saved copies unchanged. "
                                "Reprocess the readout or build the full response from crossings.")
        self.pending.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Preferred)
        self.load = self._action("Use saved settings", self.use_settings)
        self.share = self._action("Shared timer…", self._shared)
        self.share.setToolTip("Choose Individual pulses + timer and open a complete voltage trace.")
        controls = panel(note("Detector response and readout"), self.mode, tabs,
                         self._action("Open voltage or report…", self._choose),
                         self.load, self.share,
                         self._action("Save acquisition copy…", self._save),
                         note("Build uses recorded crossings. Reprocess uses the original voltage and current "
                              "readout settings. Both work offline. Shared timer requires synchronized traces."))
        self._layout(controls, [actions, self.pending])
        self.changed.connect(self._refresh)
        self.set_settings({})
        self.set_result(None)

    def _mode(self):
        self.fields["efficiency"].setEnabled(self.mode.currentIndex() == 2)
        adc = self.mode.currentIndex() == 3
        for key in ("threshold_v", "reset_v", "dead_s"):
            self.fields[key].setEnabled(not adc)
        self.extending.setEnabled(not adc)
        self.changed.emit()

    def set_settings(self, mapping):
        values = asdict(signals.Detector(**mapping))
        with C.QSignalBlocker(self):
            self.mode.setCurrentIndex(self._modes.index(values["mode"]))
            self.channel.setText(values["channel"])
            self.extending.setChecked(values["extending"])
            for key, _, scale in (*self._response, *self._readout, *self._adc):
                x = values[key]
                self.fields[key].setText(("" if x is None else str(x)) if scale is None
                                         else format(Decimal(str(x))/Decimal(str(scale)), "f"))
            self._mode()
        self._refresh()

    def _refresh(self):
        info = (self.data or {}).get("signal_info", {})
        mode = self._modes[self.mode.currentIndex()]
        self.replay.setEnabled(info.get("scope") == "hardware" and mode in ("counts", "adc"))
        self.share.setEnabled(info.get("scope") == "hardware" and mode == "counts")
        try:
            self.pending.setText(self._state(info, mode))
        except (ValueError, KeyError, ArithmeticError):
            self.pending.setText("Invalid edits")

    def _state(self, info, mode):
        if not info:
            return ""
        if mode == "off":
            return "Detection off"
        if (info["scope"] == "expectation") != (mode == "expectation"):
            return "Response pending"
        if "timer" not in info and mode != "expectation":
            return "Voltage only"
        edited = self.settings()
        keys = ("channel", "sample_s", *(k for k, _, _ in self._response))
        if "detector" in info and any(edited[k] != info["detector"][k] for k in keys):
            return "Response pending"
        if mode == "expectation":
            return "Expected voltage"
        saved = signals.saved_settings(self.data)
        window = [k for k in ("first_tick", "stop_tick") if edited[k] is not None or k not in self._auto]
        if any(edited[k] != saved[k] for k in ("mode", *info["timer"], *window) if k in edited):
            return "Readout pending"
        return "Recorded readout"

    def _settings(self, rows, mode):
        values = dict(mode=mode, channel=self.channel.text().strip(), extending=self.extending.isChecked())
        if mode == "adc":
            rows = (*rows, *self._adc)
        for key, label, scale in rows:
            text = self.fields[key].text().strip()
            if key == "efficiency" and mode != "expectation":
                continue
            if key in ("threshold_v", "reset_v", "dead_s") and mode != "counts":
                continue
            try:
                values[key] = (int(text) if text else None) if scale is None else scaled(text, scale)
            except ValueError as error:
                raise ValueError(f"Check {label}") from error
        return signals.Detector(**values)

    def settings(self):
        mode = self._modes[self.mode.currentIndex()]
        return {} if mode == "off" else asdict(self._settings((*self._response, *self._readout), mode))

    def set_result(self, result, *, readout=None):
        self.flight = result if result is not None and "event_id" in result else None
        reason = diagnostics.crossing_issue(self.flight or {})
        self.build.setEnabled(not reason)
        self.build.setToolTip(reason or "Apply Response and Readout to recorded crossings. No new flight.")
        self._show(result, readout)

    def _show(self, result, readout=None):
        info = (result or {}).get("signal_info", {})
        self.load.setEnabled("timer" in info or "detector" in info)
        if result is None or "signal_info" not in result:
            self.data = None
            self._refresh()
            message = "Open a tracking report or a full voltage CSV with time_s,voltage_v."
            if self.flight:
                message = (f"{len(result['event_id']):,} crossings at {result['hit_plane']['name']} (both directions counted). "
                           "Select a response, then choose Build from crossings." if self.build.isEnabled() else
                           self.build.toolTip())
            self._plot(None, message)
            return
        wave = signals.waveform(result)
        self.data = result
        # Stored windows have concrete bounds even when the operator selected Auto.
        inputs = asdict(readout) if readout else info.get("detector", {})
        self._auto = {key for key in ("first_tick", "stop_tick") if inputs.get(key) is None}
        self._refresh()
        title = "Linear expectation" if info["scope"] == "expectation" else "Pre-discriminator voltage"
        self._plot(wave, title)
        self.origin.setText(f"{' / '.join(info['channel'])}   ·   {info.get('plane', 'External voltage')}"
                            f"   ·   {self.origin.text()}")
        if "signal_ticks" in result:
            mode = "Shared timer" if "inputs" in info["timer"] else "Independent timer"
            self.status.setText(f"{mode}   ·   Records  {len(result['signal_ticks']):,}   ·   "
                                f"Tick window [{info['first_tick']}, {info['stop_tick']})   ·   "
                                f"Full trace dead-time losses  {result['metrics']['dead_losses']:,}")
        elif "signal_codes" in result:
            clip = f"{len(result['signal_clipped']):,} clipped" if "signal_clipped" in result else "Clipping unknown"
            self.status.setText(f"{len(result['signal_codes']):,} ADC codes   ·   {info['timer']['bits']} bits   ·   {clip}")
        elif info["scope"] == "hardware":
            self.status.setText(signals.voltage_summary(result))

    def use_settings(self):
        self.set_settings(signals.saved_settings(self.data))
        self.changed.emit()
        self.status.setText("Loaded the independent response and readout settings. The displayed record is unchanged.")

    def from_crossings(self):
        if self.flight is None:
            raise ValueError("Open a complete tracking report first")
        data = diagnostics.from_crossings(self.flight, signals.Detector(**self.settings()))
        self._show(data)
        self.recorded.emit(data)

    def _choose(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Open voltage", "", "Voltage or report (*.csv *.h5)")
        if path:
            self.open_file(path)

    def _save(self):
        if self.data is None:
            raise ValueError("Open a voltage record first")
        path = W.QFileDialog.getSaveFileName(self, "New acquisition copy", "", "Measurement (*.h5)")[0]
        if path:
            signals.export_signal(path, self.data)
            self.status.setText(f"Saved {path}")

    def compare(self, other, label=""):
        try:
            self._overlay(signals.waveform(other), label or "Comparison")
        except (ValueError, KeyError) as exc:
            self.status.setText(f"Cannot compare voltage. {exc}")

    def open_file(self, path):
        if Path(path).suffix.lower() == ".h5":
            self.set_result(signals.open_signal(path, crossings=True))
            return
        profile = signals.read_file(path)
        self.set_result(signals.voltage_data(profile, channel=self.channel.text().strip()))
        self.origin.setText(f"{Path(path).name}   ·   {len(profile.values):,} samples")

    def _shared(self):
        if self.data is None:
            raise ValueError("Open the first full voltage trace before adding the second")
        path = W.QFileDialog.getOpenFileName(self, "Second timer input", "", "Voltage or report (*.csv *.h5)")[0]
        if not path:
            return
        second = (signals.open_signal(path) if Path(path).suffix.lower() == ".h5" else
                  signals.voltage_data(signals.read_file(path), channel=Path(path).stem))
        names = ["/".join(item["signal_info"]["channel"]) for item in (self.data, second)]
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Two inputs on one timer")
        form = W.QFormLayout(dialog)
        form.addRow(note("Use two synchronized traces for the same full experiment. Both discriminators use "
                         "the current Readout settings. The timer starts ready."))
        form.addRow(note(f"A   {names[0]}\nB   {names[1]}"))
        priority = choice(["Reject ambiguous ties", "A first", "B first"])
        output = choice(names)
        form.addRow("Physical priority", priority)
        form.addRow("Send to Spectra", output)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            self.shared(second, priority.currentIndex(), output.currentIndex())

    def shared(self, second, priority=0, output=0):
        channels = tuple(tuple(item["signal_info"]["channel"]) for item in (self.data, second))
        readout = self._settings(self._readout, "counts")
        results = signals.shared_timer(self.data, second, readout, priority=(None, channels, channels[::-1])[priority])
        if output:
            self.set_result(results[output], readout=readout)
        else:
            self._show(results[output], readout)
        counts = [f"{'/'.join(c)} {r['metrics']['independent_count']} → {r['metrics']['recorded_count']}"
                  for c, r in zip(channels, results, strict=True)]
        self.status.setText(self.status.text() + "\nIndependent → shared   ·   " + "   ·   ".join(counts))
        self.recorded.emit(self.data)

    def reprocess(self):
        if self.data is None:
            raise ValueError("Open a complete pre-discriminator voltage trace first")
        mode = self._modes[self.mode.currentIndex()]
        if mode not in ("counts", "adc"):
            raise ValueError("Choose individual pulses with a timer or ADC to reprocess voltage")
        readout = self._settings(self._readout, mode)
        data = signals.reread(self.data, readout)
        self._show(data, readout)
        self.recorded.emit(data)


class SpectraPanel(_RecordPanel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scan = _line("First scan, ID or #2")
        self.reload = self._action("Load scan", self.reload_scan)
        self.relative = W.QCheckBox("Compare by base peak (view only)")
        self.bins = _line("Ticks per bin")
        self.start = _line("From")
        self.stop = _line("To")
        self.background = _line("Constant")
        self.gap = _line("Largest in window")
        self.refs = W.QPlainTextEdit()
        self.refs.setPlaceholderText("One apex per line\nFlight time (µs), m/z (Th)")
        self.refs.setMaximumHeight(92)
        self.polarity = choice(["Positive ions", "Negative ions"])
        self.fields = dict(scan=self.scan, bins=self.bins, start=self.start, stop=self.stop,
                           background=self.background, gap=self.gap)
        for field in self.fields.values():
            field.textEdited.connect(self.changed)
        self.refs.textChanged.connect(self.changed)
        self.polarity.currentIndexChanged.connect(self.changed)
        inputs = W.QWidget()
        form = W.QFormLayout(inputs)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("mzML scan", panel([self.scan, self.reload]))
        form.addRow(self._action("Open file…", self._choose), self._action("Compare…", self._compare))
        form.addRow(self.relative)
        form.addRow(self._action("Export values or MS1 mzML…", self._export))
        form.addRow("Ticks / bin", self.bins)
        form.addRow(self._action("Restore original / rebin", self.restore))
        form.addRow(self._action("Voltage relative to trigger", self.triggered))
        form.addRow(self._action("FFT · Hann amplitude", self.frequency))
        form.addRow("Window", self.start)
        form.addRow("", self.stop)
        form.addRow("Max gap", self.gap)
        form.addRow("Background", self.background)
        form.addRow(self._action("Measure in axis units", self.measure))
        form.addRow(self._action("Integrate current over window", self.integrate))
        form.addRow(note("Single-path TOF calibration"))
        form.addRow(self.polarity)
        form.addRow(self.refs)
        form.addRow(self._action("Fit and apply within references", self.calibrate))
        controls = panel(inputs, note("CSV headers\ntime_s or flight_time_s with voltage_v or current_a\n"
                                        "mz_th or centroid_th with intensity"))
        self._layout(controls)
        self.set_settings({})
        self.set_result(None)

    def settings(self):
        return dict({k: v.text() for k, v in self.fields.items()},
                    references=self.refs.toPlainText(), polarity=self.polarity.currentIndex())

    def set_settings(self, mapping):
        values = dict(bins="1", background="0") | mapping
        with C.QSignalBlocker(self):
            for key, field in self.fields.items():
                field.setText(str(values.get(key, "")))
            self.refs.setPlainText(values.get("references", ""))
            self.polarity.setCurrentIndex(values.get("polarity", 0))

    def set_result(self, result):
        self.original = None
        self.mzml = None
        self.reload.setEnabled(False)
        self.data = result if result is not None and "signal_info" in result else None
        self.title = "Flight-time spectrum" if self.data and "signal_ticks" in result else "Voltage trace"
        if self.data and result["signal_info"]["scope"] == "expectation":
            self.title = "Expected voltage"
        if self.data and "signal_codes" in result:
            self.title = "Digitized voltage"
        try:
            self.restore()
        except (ValueError, KeyError) as error:
            self._plot(None, str(error))

    def restore(self):
        if self.data:
            self.original = self._spectrum(self.data)
        if self.original is None:
            self._plot(None, "Open an mzML scan, a waveform or a spectrum. No instrument model is required.")
        else:
            self._plot(self.original, self.title)

    def _spectrum(self, data):
        return signals.spectrum(data, bin_ticks=int(self.bins.text()) if "signal_ticks" in data else 1)

    def triggered(self):
        if self.data is None:
            raise ValueError("Open a detector acquisition with a known trigger")
        self._plot(signals.waveform(self.data, triggered=True), "Pre-discriminator voltage")

    def _path(self):
        return W.QFileDialog.getOpenFileName(self, "Open measurement", "",
                                              "Measurements (*.mzML *.mzML.gz *.csv *.h5)")[0]

    def _choose(self):
        path = self._path()
        if path:
            self.open_file(path)

    def open_file(self, path):
        if Path(path).suffix.lower() == ".h5":
            self.set_result(signals.open_signal(path))
            return
        self.original = signals.read_file(path, scan=self.scan.text().strip())
        self.data = None
        self.mzml = path if str(path).lower().endswith((".mzml", ".mzml.gz")) else None
        self.reload.setEnabled(self.mzml is not None)
        self.title = Path(path).name
        self.restore()

    def reload_scan(self):
        if self.mzml:
            self.open_file(self.mzml)

    def _require(self):
        if self.current is None:
            raise ValueError("Open a measurement first")
        return self.current

    def _compare(self):
        self._require()
        path = self._path()
        if not path:
            return
        other = (self._spectrum(signals.open_signal(path))
                 if Path(path).suffix.lower() == ".h5" else signals.read_file(path, scan=self.scan.text().strip()))
        self._overlay(other, f"{Path(path).name} · {other.origins[0].record}", relative=self.relative.isChecked())

    def compare(self, other, label=""):
        try:
            self._overlay(self._spectrum(other), label or "Comparison", relative=self.relative.isChecked())
        except (ValueError, KeyError) as exc:
            self.status.setText(f"Cannot compare spectra. {exc}")

    def _export(self):
        current = self._require()
        path = W.QFileDialog.getSaveFileName(self, "New export", "", "Values only (*.csv);;MS1 (*.mzML)")[0]
        if path:
            signals.export_spectrum(path, current)
            self.status.setText(f"Saved {path}")

    def measure(self):
        window = dict(start=self.start, stop=self.stop, max_gap=self.gap)
        options = {k: float(v.text()) if v.text().strip() else None for k, v in window.items()}
        self.status.setText(signals.report(self._require(), background=float(self.background.text()), **options))
        for line in list(self.axes.lines):
            if line.get_gid() == "measurement":
                line.remove()
        for edge in (options["start"], options["stop"]):
            if edge is not None:
                self.axes.axvline(edge, color=style.SELECTED, linestyle=":", gid="measurement")
        self.canvas.draw_idle()

    def frequency(self):
        result = signals.frequency(self._require())
        self._plot(result, "Hann amplitude spectrum")

    def integrate(self):
        if not all(edit.text().strip() for edit in (self.start, self.stop, self.gap)):
            raise ValueError("Set window start, stop and maximum gap in µs")
        net = signals.integrate_current(self._require(), start_s=scaled(self.start.text(), 1.e-6),
                                        stop_s=scaled(self.stop.text(), 1.e-6), max_gap_s=scaled(self.gap.text(), 1.e-6),
                                        baseline_a=float(self.background.text()))
        self.status.setText(f"Net charge {net.values[0]:.8g} C   ·   Mean current {net.mean_current().values[0]:.8g} A")

    def calibrate(self):
        references = []
        for row in self.refs.toPlainText().splitlines():
            if row.strip():
                time, mz = row.replace(",", " ").split()
                references.append((scaled(time, 1.e-6), float(mz)))
        result, residuals = signals.calibrate(self._require(), references, polarity=(1, -1)[self.polarity.currentIndex()])
        self._plot(result, "Calibrated range")
        self.status.setText("Fit residuals (ppm)   " + ", ".join(f"{v:.4g}" for v in residuals))
