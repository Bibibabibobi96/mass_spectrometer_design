"""The offline application paths share the original crossing record and hardware clock."""

from dataclasses import replace

import numpy as np
import pytest

from msdesign.application import signals
from msdesign.application.conditions import Study
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles.release import ParticleRelease
from msdesign.physics.species import ion
from msdesign.tracing.observations import Observation
from msdesign.tracing.terminal import StopReason, TrackEnd


def test_direction_repeated_visits_dead_time_and_coverage(tmp_path):
    plane = ObservationPlane.axial("sensitive", 0., "plate", radius_m=.001)
    ids = (2**55+3, 7)
    source = ParticleRelease(ion(100, 1), ids, [1., 1.], [0., 0.], np.zeros((2, 3)), np.zeros((2, 3)),
                             weight_kind="count", weight_basis="individual", cohort="pulse")
    ends = [TrackEnd.at_state(i, StopReason.DURATION, 1.e-6, (0.,)*3, (0.,)*3) for i in ids]
    rows = [(ids[0], t*1.e-9, plane.center_m, (0., 0., sign*12.), 0, sign, visit)
            for t, sign, visit in [(50., 1, 1), (75., -1, 1), (100., 1, 2)]]
    obs = Observation.from_crossings(source, [plane], rows, ends, method="directed test")
    settings = dict(mode="counts", dead_s=100.e-9, first_tick=80)

    def acquire(observation=obs, **changes):
        return signals.analyze({}, Study(analysis=settings | changes), observation=observation,
                               plane=plane, direction=1)

    run = acquire()
    np.testing.assert_array_equal(run["incident_id"], [ids[0], ids[0]])
    np.testing.assert_array_equal(run["incident_crossing"], [1, 2])
    assert run["metrics"]["dead_losses"] == 1 and not len(run["signal_ticks"])
    later = signals.reread(run, signals.Detector(**(settings | {"dead_s": 0.})))
    profile = signals.spectrum(later, bin_ticks=7)
    assert profile.values.sum() == 1 and profile.x[0] == 80*1.e-9
    assert signals.waveform(later).values.max() == pytest.approx(.1)
    assert not len(run["signal_ticks"])
    with pytest.raises(ValueError, match="history"):
        signals.analyze({}, Study(analysis=settings, duration_s=2.e-6),
                        observation=obs, plane=plane, direction=1)
    weighted = replace(obs, source=replace(source, weight=[2., 1.]))
    with pytest.raises(ValueError, match="weighted"):
        acquire(weighted)
    predicted = acquire(weighted, mode="expectation", efficiency=.5)
    assert "signal_ticks" not in predicted
    np.testing.assert_allclose(predicted["signal_v"], run["signal_v"])
    with pytest.raises(ValueError, match="expected"):
        signals.reread(predicted, signals.Detector(**settings))
    signals.export_spectrum(tmp_path/"predicted.csv", signals.waveform(predicted))
    with pytest.raises(ValueError, match="voltage"):
        signals.voltage_data(signals.read_file(tmp_path/"predicted.csv"), channel="A")
    b = acquire(channel="B")
    timer = signals.Detector(mode="counts", dead_s=0.5e-9)
    with pytest.raises(ValueError, match="arbitration"):
        signals.shared_timer(run, b, timer)
    order = (b["signal_info"]["channel"], run["signal_info"]["channel"])
    left, right = signals.shared_timer(run, b, timer, priority=order)
    assert not len(left["signal_ticks"]) and len(right["signal_ticks"]) == 2
    assert left["metrics"]["independent_count"] == right["metrics"]["independent_count"] == 2
    with pytest.raises(ValueError, match="full experiment window"):
        signals.shared_timer(run, acquire(channel="B", sample_s=3.e-9), timer)


def test_rebuild_signal_from_portable_motion(tmp_path):
    from msdesign.application import diagnostics, simulation
    from msdesign.application.projects import open_bundle, save_bundle
    from msdesign.tracing.motion import MotionOrigin

    study = Study(analysis={"mode": "counts"})
    raw = simulation._reference(None, None, study, simulation.births(study.source),
                                (simulation.observation_plane(study),), magnetic_field=None, gas=None, channel=None)
    obs = raw["observation"]
    raw["observation"] = replace(obs, origin=MotionOrigin(obs.source, "trial-A"))
    report = simulation.summarize(raw, study)
    save_bundle(tmp_path/"data.zip", report=report, track_ids=[1])
    files, _ = open_bundle(tmp_path/"data.zip", tmp_path/"copy")
    data = signals.open_signal(files["result.h5"], crossings=True)
    assert "position_m" not in data
    detector = signals.Detector(mode="counts")
    rebuilt = diagnostics.from_crossings(data, detector)
    assert rebuilt["signal_info"]["source"] == report["signal_info"]["source"] == "trial-A"
    np.testing.assert_array_equal(rebuilt["signal_ticks"], report["signal_ticks"])
    del data["event_direction"]
    with pytest.raises(ValueError, match="event_direction"):
        diagnostics.from_crossings(data, detector)


def test_independent_profile_calibration_and_reported_centroids(tmp_path):
    path = tmp_path/"flight.csv"
    path.write_text("flight_time_s,voltage_v\n0,0\n1,0\n2,2\n3,3\n4,2\n5,0\n6,0\n")
    flight = signals.read_file(path)
    result, residuals = signals.calibrate(flight, [(1., 1.), (5., 25.)], polarity=1)
    np.testing.assert_allclose(residuals, 0., atol=1.e-8)
    np.testing.assert_allclose(result.x/signals.THOMSON, [1., 4., 9., 16., 25.])
    assert len(flight.x) == 7 and "Resolving power" in signals.report(result)
    assert "incomplete" in signals.report(result, max_gap=1.)
    signals.export_spectrum(tmp_path/"mass.csv", result)
    np.testing.assert_equal(signals.read_file(tmp_path/"mass.csv").values, result.values)
    with pytest.raises(ValueError, match="trigger"):
        signals.calibrate(result, [(1., 1.), (5., 25.)], polarity=1)
    path.write_text("centroid_th,intensity\n100,2\n101,5\n102,3\n")
    centroids = signals.read_file(path)
    assert "No profile" in signals.report(centroids)
    with pytest.raises(ValueError, match="voltage"):
        signals.voltage_data(centroids, channel="A")
