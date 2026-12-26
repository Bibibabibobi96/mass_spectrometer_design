"""Open independent experimental records and replay a complete channel without a solver."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("msdesign_gui")
pytest.importorskip("PySide6")
from PySide6 import QtCore as C, QtWidgets as W

from msdesign.application import diagnostics, signals
from msdesign.application.cases import CASES
from msdesign.application.simulation import run
from msdesign.store.codecs.report import write_report
from msdesign_gui.signals import DetectionPanel, SpectraPanel


def test_open_reprocess_and_analyze(tmp_path, monkeypatch):
    app = W.QApplication.instance() or W.QApplication([])
    detector, spectra = DetectionPanel(), SpectraPanel()
    detector.recorded.connect(spectra.set_result)
    changed = []
    detector.changed.connect(lambda: changed.append(True))
    assert not detector.settings()
    detector.set_settings(dict(mode="counts", sample_s=1.e-9, tick_s=1.e-9))
    assert not changed and detector.settings()["sample_s"] == 1.e-9
    detector.extending.setChecked(True)
    assert changed and detector.settings()["extending"]
    waveform = tmp_path/"channel.csv"
    waveform.write_text("time_s,voltage_v\n0,0\n1e-9,.1\n2e-9,0\n3e-9,0\n4e-9,0\n")
    detector.open_file(waveform)
    assert detector.share.isEnabled()
    detector.reprocess()
    assert spectra.current.values.sum() == 1
    detector.setAttribute(C.Qt.WA_DontShowOnScreen)
    detector.resize(1502, 430)
    detector.show()
    detector.findChild(W.QTabWidget).setCurrentIndex(1)
    threshold = detector.fields["threshold_v"]
    threshold.setText("120")
    view = detector.findChild(W.QScrollArea)
    for width, height in ((1502, 430), (850, 320)):
        detector.resize(width, height)
        app.processEvents()
        view.verticalScrollBar().setValue(view.verticalScrollBar().maximum() if height == 320 else 0)
        assert detector.size() == C.QSize(width, height) and detector.pending.text() == "Readout pending"
        for widget in (detector.build, detector.replay, detector.pending):
            assert widget.visibleRegion().boundingRect() == widget.rect()
    assert spectra.current.values.sum() == 1
    detector.replay.click()
    assert spectra.current.values.sum() == 0 and "pending" not in detector.pending.text()
    threshold.setText("")
    detector.replay.click()
    assert "Invalid edits" in detector.pending.text() and "failed" in detector.status.text()
    threshold.setText("25")
    detector.replay.click()
    assert spectra.current.values.sum() == 1
    archived = tmp_path/"acquisition.h5"
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args: (str(archived), ""))
    detector._save()
    detector.open_file(archived)
    spectra.open_file(archived)
    spectra.compare(detector.data)
    assert len(spectra.axes.patches) == 2
    spectra.set_settings(dict(bins="2", references="1 1\n5 25"))
    spectra.restore()
    assert len(spectra.current.values) == 2
    exported = tmp_path/"bins.csv"
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *args: (str(exported), ""))
    spectra._export()
    spectra.open_file(exported)
    assert spectra.current.values.sum() == 1
    second = tmp_path/"second.csv"
    second.write_text("time_s,voltage_v\n0,0\n1e-9,0\n2e-9,.1\n3e-9,0\n4e-9,0\n")
    other = signals.voltage_data(signals.read_file(second), channel="B")
    detector.fields["first_tick"].setText("1")
    detector.shared(other, output=1)
    assert detector.data["metrics"]["independent_count"] == 1
    assert detector.data["metrics"]["dead_losses"] == 1 and spectra.current.values.sum() == 0
    detector.set_settings(dict(mode="adc", sample_s=1.e-9, tick_s=1.e-9, bits=8, lower_v=0., upper_v=.2))
    assert not detector.share.isEnabled()
    detector.open_file(archived)
    detector.reprocess()
    assert "signal_ticks" not in detector.data and spectra.current.unit == "code"
    assert list(spectra.current.values) == [0., 128., 0., 0., 0.]
    detector.fields["tick_s"].setText(".25")
    detector.reprocess()
    assert "FWHM" in signals.report(spectra.current)
    detector.fields["upper_v"].setText(".08")
    detector.reprocess()
    assert "1 clipped" in detector.status.text()
    clipped = tmp_path/"clipped.h5"
    signals.export_signal(clipped, detector.data)
    spectra.open_file(clipped)
    assert signals.report(spectra.current) == "clipped"
    with pytest.raises(ValueError, match="clipping"):
        signals.export_spectrum(tmp_path/"clipped.csv", spectra.current)
    other = tmp_path/"profile.csv"
    other.write_text("flight_time_s,voltage_v\n1e-6,0\n2e-6,.2\n3e-6,.3\n4e-6,.2\n5e-6,0\n")
    spectra.open_file(other)
    monkeypatch.setattr(spectra, "_path", lambda: str(other))
    spectra._compare()
    assert len(spectra.figure.axes[0].lines) == 2
    spectra.calibrate()
    spectra.measure()
    assert "FWHM" in spectra.status.text() and "Resolving power" in spectra.status.text()
    spectra.restore()
    assert spectra.current.axis.quantity == "flight_time"
    current = tmp_path/"current.csv"
    current.write_text("time_s,current_a\n0,0\n1e-6,1\n2e-6,0\n")
    spectra.open_file(current)
    spectra.set_settings(dict(start="0", stop="2", gap="1"))
    spectra.integrate()
    assert "1e-06 C" in spectra.status.text()
    spectra.frequency()
    assert spectra.current.axis.unit == "Hz"
    app.processEvents()
    detector.close()
    spectra.close()


def test_build_response_offline_from_retained_crossings(tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    d, t, s = CASES["R12 Collector and pulse readout"]()
    result = run(d, t, replace(s, analysis={}))
    path = tmp_path/"motion.h5"
    write_report(path, result)
    detector, spectra = DetectionPanel(), SpectraPanel()
    detector.recorded.connect(spectra.set_result)
    detector.set_settings({"mode": "expectation"})
    for kind in ("relative", "importance"):
        detector.set_result(dict(result, weight_kind=kind))
        assert not detector.build.isEnabled() and kind in detector.origin.text()
        assert "count weights" in detector.origin.text()
    detector.open_file(path)
    assert detector.build.isEnabled() and "position_m" not in detector.flight
    detector.set_settings(s.analysis)
    detector.build.click()
    assert spectra.current.values.sum() == 5 and len(detector.data["incident_id"]) == 8
    for panel in (detector, spectra):
        assert detector.data["signal_info"]["source"] in panel.origin.text()
    detector.fields["delay_s"].setText("1")
    ticks = detector.data["signal_ticks"]
    detector.replay.click()
    assert "Response pending" in detector.pending.text()
    np.testing.assert_equal(detector.data["signal_ticks"], ticks)
    detector.build.click()
    assert "pending" not in detector.pending.text()
    np.testing.assert_equal(detector.data["signal_ticks"], ticks+1)
    spectra.triggered()
    assert spectra.current.axis.quantity == "flight_time" and spectra.current.unit == "V"
    detector.set_settings({})
    detector.use_settings()
    assert detector.settings()["delay_s"] == 1.e-9
    with pytest.raises(ValueError, match="complete two-way"):
        diagnostics.from_crossings(dict(result, event_complete=False), signals.Detector(mode="counts"))
    with pytest.raises(ValueError, match="birth population"):
        diagnostics.from_crossings(dict(result, weight=2*result["weight"]), signals.Detector(mode="counts"))
    app.processEvents()
    detector.close()
    spectra.close()
