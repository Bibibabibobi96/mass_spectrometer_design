"""Study overlays respect the active camera, exact particle IDs and recorded gaps."""

import numpy as np
import pytest

pytest.importorskip("msdesign_gui")
pytest.importorskip("PySide6")
from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtTest import QTest

from msdesign.application.conditions import Source, Study
from msdesign.application.simulation import run
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.orthogonal_accelerator.acceleration import Accelerator
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign_gui.layers import Layers
from msdesign_gui.viewport import Viewport


def test_preview_overlay_pick_and_clear():
    app = W.QApplication.instance() or W.QApplication([])
    pid = 2**53+1
    study = Study(source=Source(shape="table", rows=((pid, 1, 0, 0, 0, 0, 0, 0, 1000),)),
                  duration_s=3e-6, max_step_s=1e-7, samples=13, points_m=((.0004, 0, .001),),
                  magnet=(dict(kind="uniform", magnetic_t=(0, 0, .01)),))
    host = Viewport()
    try:
        host.resize(740, 580)
        host.show()
        app.processEvents()
        view = host.view
        canvas = view.interactor
        ratio = canvas.devicePixelRatioF()
        view.ren_win.SetSize(round(canvas.width()*ratio), round(canvas.height()*ratio))
        view.camera_position = [(0, -.01, .0015), (0, 0, .0015), (0, 0, 1)]
        view.camera.parallel_scale = .0025
        original = set(view.actors)
        layers = Layers(host)
        layers.preview(study)
        assert "Emission velocity" in layers.actors
        oa = Accelerator((), (ObservationPlane.axial("repeller", 0.),
                              ObservationPlane.axial("exit_grid", .001, radius_m=.001)))
        pose = Placement(np.diag([-1, 1, -1]), (0., 0., .00225))
        result = run(Assembly((Mount("OA", oa, pose),)), None, study)
        np.testing.assert_array_equal(layers.rows["Births"].position_m, result["birth_position_m"])
        layers.set_result(result, study, "Trial")
        layers.field.setCurrentIndex(layers.field.findData("magnetic_t"))
        assert "Field vectors" in layers.actors and view.camera.parallel_scale == .0025
        assert layers.rows["First directed hits"].time_s.tolist() == result["hit_time_s"].tolist()
        picked = []
        layers.picked.connect(picked.append)
        view.renderer.SetWorldPoint(*result["position_m"][5], 1.)
        view.renderer.WorldToDisplay()
        x, y, _ = view.renderer.GetDisplayPoint()
        position = C.QPoint(round(x/ratio), round(canvas.height()-(y+1)/ratio))
        QTest.mouseClick(canvas, C.Qt.LeftButton, C.Qt.NoModifier, position)
        assert picked == [pid] and layers.highlights
        layers.select_particle(None)
        assert picked == [pid] and not layers.highlights
        layers.set_result(dict(result, track_paths=((0, 5), (6, 13))), study, "Gap")
        assert layers.actors["Tracks"].mapper.dataset.n_lines == 2
        assert not layers.actors["Grid crossings"].visibility
        layers.actors["Tracks"].visibility = False
        layers.actors["Grid crossings"].visibility = True
        QTest.mouseClick(canvas, C.Qt.LeftButton, C.Qt.NoModifier, position)
        assert picked == [pid, pid] and "OA/exit_grid · direction -1 · visit 1" in layers.detail.text()
        layers.clear()
        assert set(view.actors) == original
    finally:
        host.view.close()
        host.close()
