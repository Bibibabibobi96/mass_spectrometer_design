"""Study overlays respect the active camera, exact particle IDs and recorded gaps."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("msdesign_gui")
pytest.importorskip("PySide6")
from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtTest import QTest

from msdesign.application.cases import CASES
from msdesign.application.conditions import Source, Study
from msdesign.application.simulation import run
from msdesign.assemblies.assembly import Assembly, Mount
from msdesign.components.orthogonal_accelerator.acceleration import AxialAccelerator
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane
from msdesign.model_io.model import document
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
        oa = AxialAccelerator((ObservationPlane.axial("repeller", 0., radius_m=.001),
                              ObservationPlane.axial("exit_grid", .001, radius_m=.001)))
        pose = Placement(np.diag([-1, 1, -1]), (0., 0., .00225))
        design = Assembly((Mount("OA", oa, pose),))
        host.install(design, {})
        host.actors["OA", "exit_grid"].visibility = False
        layers = Layers(host, lambda: design)
        layers.preview(study)
        assert "Emission velocity" in layers.actors
        assert layers.actors["Design plane · OA/repeller"].center[2] == pytest.approx(.00225)
        assert "Design plane · OA/exit_grid" not in layers.actors
        result = run(design, None, study)
        np.testing.assert_array_equal(layers.groups[0].rows["Births"].position_m, result["birth_position_m"])
        model = document(design)
        layers.set_result(result, study, "Trial", model=model)
        trial = layers.groups[0]
        trial.field.setCurrentIndex(trial.field.findData("magnetic_t"))
        assert "Field vectors" in layers.actors and view.camera.parallel_scale == .0025
        assert trial.rows["First directed hits"].time_s.tolist() == result["hit_time_s"].tolist()
        picked = []
        layers.picked.connect(picked.append)
        view.renderer.SetWorldPoint(*result["position_m"][5], 1.)
        view.renderer.WorldToDisplay()
        x, y, _ = view.renderer.GetDisplayPoint()
        position = C.QPoint(round(x/ratio), round(canvas.height()-(y+1)/ratio))
        QTest.mouseClick(canvas, C.Qt.LeftButton, C.Qt.NoModifier, position)
        assert picked == [pid] and trial.highlights
        layers.select_particle(None)
        assert picked == [pid] and not trial.highlights
        other = replace(study, time_s=1.e-6, magnet=(dict(kind="uniform", magnetic_t=(0, 0, .02)),))
        assert not layers.overlay(result, study, "Moved", model=document(Assembly((Mount("OA", oa),))))
        assert layers.overlay(run(design, None, other), other, "Twice B", model=model)
        second = layers.groups[1]
        second.field.setCurrentIndex(second.field.findData("magnetic_t"))
        assert second.reading.time_s == 1.e-6 and trial.reading.time_s == 0.
        assert second.color != trial.color and second.rows["Tracks"].trial == "Twice B"

        def length(group):
            return group.actors["Field vectors"].mapper.dataset.length

        assert length(second) == pytest.approx(2*length(trial), rel=1.e-5)
        layers.lock.setChecked(False)
        assert length(second) == pytest.approx(length(trial), rel=1.e-5)
        third = replace(study, source=replace(study.source, cohort="other"))
        assert layers.overlay(run(design, None, third), third, "New population", model=model)
        layers.select_particle(pid)
        assert trial.highlights and second.highlights and not layers.groups[2].highlights
        layers.sources.item(1).setCheckState(C.Qt.Unchecked)
        assert trial.highlights and not second.highlights and not second.actors["Tracks"].visibility
        layers.sources.item(0).setCheckState(C.Qt.Unchecked)
        QTest.mouseClick(canvas, C.Qt.LeftButton, C.Qt.NoModifier, position)
        assert picked.pop() is None and "New population" in layers.detail.text()
        layers.remove.click()
        assert len(layers.groups) == 2 and view.camera.parallel_scale == .0025
        layers.set_result(dict(result, track_paths=((0, 5), (6, 13))), study, "Gap")
        assert layers.actors["Tracks"].mapper.dataset.n_lines == 2
        assert not layers.actors["Grid crossings"].visibility
        layers.actors["Tracks"].visibility = False
        layers.actors["Grid crossings"].visibility = True
        QTest.mouseClick(canvas, C.Qt.LeftButton, C.Qt.NoModifier, position)
        assert picked == [pid, pid] and "OA/exit_grid · direction -1 · visit 1" in layers.detail.text()
        layers.clear()
        assert ("OA", "exit_grid") in host.actors
        host.reset()
        assert set(view.actors) == original
    finally:
        host.view.close()
        host.close()


def test_installed_capture_gas_refinement_and_magnetic_sources():
    app = W.QApplication.instance() or W.QApplication([])
    host = Viewport()
    try:
        design, _, study = CASES["R05 Two-pressure capture and quench"]()
        pose = Placement(np.diag([-1, 1, -1]), (.03, 0., 0.))
        design = Assembly((Mount("ip", design.mounts[0].part, pose),))
        layers = Layers(host, lambda: design)
        bounds = ((.009, -.001, -.001), (.011, .001, .001))
        layers.preview(replace(study, accuracy=dict(refinements=((("ip", "LP"), bounds, 1.e-4),))))
        assert layers.actors["Gas 1"].bounds[0] == pytest.approx(.030)
        assert layers.actors["Gas 2"].bounds[1] == pytest.approx(.030)
        items = layers.groups[0].list
        labels = [item.text() for item in items.findItems("Gas window", C.Qt.MatchStartsWith)]
        assert "1 Pa" in labels[0] and "0.2 Pa" in labels[1]
        assert layers.actors["Region 1"].bounds[0] == .009
        expected = pose.position((.007, 0., 0.))
        np.testing.assert_allclose(layers.actors["Capture window · ip"].center, expected)
        np.testing.assert_allclose(layers.groups[0].result["points_m"], [expected])
        c = np.sqrt(.5)
        tilt = Placement(((c, -c, 0.), (c, c, 0.), (0., 0., 1.)), (.03, .01, 0.))
        design = Assembly((Mount("ip", design.mounts[0].part, tilt),))
        layers.set_result({}, study, "Tilted")
        for key, side in (("Gas 1", -1), ("Gas 2", 1)):
            points = layers.actors[key].mapper.dataset.points
            distance = side * tilt.local_position(points)[:, 0]
            assert distance.min() == pytest.approx(0., abs=1.e-9) and distance.max() > .005
        design = None
        layers.preview(Study(gas=replace(study.gas, axis="y", knots_m=(.001,))))
        assert layers.actors["Gas 1"].bounds[3] == pytest.approx(.001)
        layers.preview(Study(magnet=(
            dict(kind="coil", current_a=2., radius_m=.004, translation_m=(.001, 0., 0.)),
            dict(kind="wire", current_a=1., length_m=.008, rotation=((0, 0, 1), (0, 1, 0), (-1, 0, 0))),
            dict(kind="sphere", radius_m=.002, magnetization_a_m=1.e4))))
        assert layers.actors["Magnet 1"].center[0] == pytest.approx(.001)
        assert layers.actors["Magnet 2"].bounds[:2] == (-.004, .004)
        assert layers.actors["Magnet 3"].bounds[5] == pytest.approx(.002)
        magnetic = Study(action="magnetostatic", backend="comsol", magnet=(
            dict(kind="winding", current_a=2., turns=100, r_m=(.003, .004), z_m=(-.002, .002)),
            dict(kind="permanent", remanence_t=.2, mu_r=1.1, r_m=(0., .002), z_m=(-.004, -.003)),
            dict(kind="pole", mu_r=300., r_m=(.002, .004), z_m=(.003, .004))))
        for preview in (Study(action="voltages"), Study(action="field"), magnetic):
            layers.preview(preview)
            assert not {"Births", "Observation plane"} & layers.actors.keys()
            assert ("Probe sites" in layers.actors) == (preview.action != "voltages")
        data = dict(points_m=np.array([[0., .001, 0.]]), field_time_s=np.array([0.]),
                    magnetic_t=np.array([[[0., 0., .01]]]))
        layers.set_result(data, magnetic, "B", model=None)
        assert "Requested air cylinder" in layers.actors
        assert layers.actors["Magnet 3"].bounds[-2:] == pytest.approx((.003, .004))
        assert "Field vectors" in layers.actors and "Tracks" not in layers.actors
        layers.clear()
    finally:
        host.view.close()
        host.close()
