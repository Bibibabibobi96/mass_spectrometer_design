"""Open independent experimental records and replay a complete channel without a solver."""

import pytest

pytest.importorskip("msdesign_gui")
pytest.importorskip("PySide6")
from PySide6 import QtWidgets as W

from msdesign.application import signals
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
    detector.reprocess()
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
    detector.open_file(archived)
    detector.reprocess()
    assert "signal_ticks" not in detector.data and spectra.current.unit == "code"
    assert list(spectra.current.values) == [0., 128., 0., 0., 0.]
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
