import csv
from dataclasses import replace
import sys

import numpy as np
import pytest

from msdesign.adapters import simion
from msdesign.adapters.simion.requests import birth_binding
from msdesign.analysis.beam import transmission
from msdesign.fields.drive import RFDrive
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing.motion import SampledTrack
from msdesign.tracing.terminal import StopReason, TrackEnd


def source():
    return ParticleRelease(species=ion(100., 1), particle_id=[17, 83], weight=[1., 3.],
                            time_s=[2e-6, 3e-6], position_m=[[.001, 0., 0.], [0., 0., 0.]],
                            velocity_m_s=[[1000., 0., 0.], [0., 0., 0.]])


def write_raw(work, rows):
    (work / "config.lua").write_text(birth_binding(source()) + "\nreturn {}\n")
    (work / "fly_started").write_bytes(b"started\n")
    (work / "fly_completed").write_bytes(b"completed\n")
    with (work / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("kind ion tof_us x_mm y_mm z_mm vx_mm_us vy_mm_us vz_mm_us instance splat".split())
        for kind, ion, t, x, vx, *splat in rows:
            writer.writerow([kind, ion, t, x, 0, 0, vx, 0, 0, 1, *(splat or [0])])


def test_native_track_projection_counts_crossings_and_excludes_touch(tmp_path):
    write_raw(tmp_path, [
        ("birth", 1, 0, 1, 1),  # born on the plane
        ("step", 1, 1, 2, 1), ("step", 1, 2, 1, 0), ("step", 1, 3, 2, 1),  # touch
        ("step", 1, 4, 0, -1), ("step", 1, 5, 2, 3), ("duration", 1, 6, 3, 1),
        ("birth", 2, 0, 0, 0), ("duration", 2, 6, 0, 0),
    ])
    plane = ObservationPlane("cross", (.001, 0, 0), normal=(1, 0, 0))
    mother = source()
    tracks = simion.read_trajectories(tmp_path, mother)
    other = replace(mother, particle_id=[2**53, 2**53 + 1])
    with pytest.raises(ValueError, match="槽位"):
        simion.read_trajectories(tmp_path, other)
    with pytest.raises(ValueError, match="母群"):
        simion.read_flight(tmp_path, other, (plane,), tracks=tracks)
    with pytest.raises(ValueError, match="母群"):
        replace(tracks, tracks=tracks.tracks[::-1])
    obs = simion.read_flight(tmp_path, mother, (plane,), tracks=tracks)
    report = obs.select(plane=plane, direction=1)
    assert transmission(mother, report) == .25
    assert all(e.reason is StopReason.DURATION and e.loss is None for e in obs.ends)
    np.testing.assert_array_equal(report.particle_id, [17])
    np.testing.assert_allclose(report.time_s, [6.5e-6], rtol=0., atol=1e-16)
    assert obs.select(plane=plane, direction=-1).particle_id.size == 0
    (tmp_path / "config.lua").write_text("return {}\n")
    with pytest.raises(ValueError, match="槽位"):
        simion.read_trajectories(tmp_path, mother)
    (tmp_path / "config.lua").write_text(birth_binding(other) + "\nreturn {}\n")
    assert [t.particle_id for t in simion.read_trajectories(tmp_path, other).tracks] == [2**53, 2**53 + 1]


def test_oblique_rectangle_preserves_orientation_and_crossing_direction(tmp_path):
    from msdesign.geometry.placement import Placement
    from msdesign.store import read_observations, write_observations

    pose = Placement([[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]], [.1, -.02, .04])
    local = ObservationPlane.axial("slot", 0., half_widths_m=(.002, .0005))
    plane = local.placed(pose, instance="tilt")
    assert plane.in_aperture(pose.position([.001, 0, 0]))
    assert not plane.in_aperture(pose.position([0, .001, 0]))
    assert plane.scaled(.5, origin_m=plane.center_m).center_m == plane.center_m
    with pytest.raises(ValueError, match="正交"):
        replace(plane, width_axis=plane.normal)
    with pytest.raises(ValueError, match="单位"):
        replace(plane, normal=(0., 0., 2.))
    # The crossing is forward along the authored normal, despite negative world z speed.
    point = pose.position([.001, 0, 0])
    v = np.array([2., 0., -1.])
    beam = ParticleRelease(ion(100, 1), [17], [1.], [0.], [point-.001*v], [v])
    track = SampledTrack([0., .002], [point-.001*v, point+.001*v], [v, v],
                         TrackEnd(17, StopReason.DURATION, complete=True, stop_s=.002))
    rotated = replace(plane, instance="other", width_axis=(0, 1, 0))
    obs = simion.read_flight(tmp_path, beam, (plane, rotated), tracks=simion.FlightTracks(tmp_path, beam, (track,)))
    assert obs.direction.tolist() == [1] and obs.plane_index.tolist() == [0]
    assert obs.time_s[0] == pytest.approx(.001)
    with pytest.raises(ValueError, match="唯一"):
        obs.select(plane="slot", direction=1)
    write_observations(tmp_path/"oblique", beam, obs)
    _, cold = read_observations(tmp_path/"oblique")
    assert cold.planes == (plane, rotated)
    assert cold.select(plane=plane.key, direction=1).particle_id.tolist() == [17]


def test_failed_contact_callback_does_not_replace_accepted_terminal_time(tmp_path):
    write_raw(tmp_path, [
        ("birth", 1, 0, 1, 1), ("step", 1, 2, 2, 1),
        ("step", 1, 2.001, 2., 1, -1), ("terminal", 1, 2., 2., 1, -1),
        ("birth", 2, 0, 0, 0), ("duration", 2, 2, 0, 0),
    ])
    track, _ = simion.read_trajectories(tmp_path, source()).tracks
    assert track.end.reason is StopReason.CONTACT and track.end.loss is None
    np.testing.assert_array_equal(track.time_s, [2e-6, 4e-6])


def test_duration_rollback_uses_native_accepted_state(tmp_path, monkeypatch):
    write_raw(tmp_path, [
        ("birth", 1, 0, 1, 1), ("step", 1, 2, 2, 1),
        ("step", 1, 2.001, 3., 1), ("duration", 1, 2., 2., 1),
        ("birth", 2, 0, 0, 0), ("duration", 2, 2, 0, 0),
    ])
    track, _ = simion.read_trajectories(tmp_path, source()).tracks
    assert track.end.reason is StopReason.DURATION and track.end.stop_s is None
    assert track.end.last.time_s == 4e-6
    np.testing.assert_array_equal(track.time_s, [2e-6, 4e-6])
    np.testing.assert_allclose(track.position_m[:, 0], [.001, .002])
    edge = ObservationPlane("rollback", (.002, 0, 0), normal=(1, 0, 0))
    assert not simion.read_flight(tmp_path, source(), [edge]).time_s.size

    # Replacing both Parquet tables with a valid pair for another plane must
    # only re-extract from the accepted steps, never relabel the other events.
    from msdesign.compute.flight import extract
    from msdesign.store import write_observations
    work = tmp_path / "attempt"
    work.mkdir()
    for name in ("config.lua", "trajectory.csv", "fly_started", "fly_completed"):
        (tmp_path/name).rename(work/name)
    mother = source()
    requested = (ObservationPlane("x", (.0015, 0, 0), normal=(1, 0, 0)),)
    obs = extract(work, mother, requested, tracer=simion)
    assert obs.ends[0].last == track.end.last and obs.ends[0].stop_s is None
    folder, = (tmp_path/"observations").iterdir()
    folder.rename(tmp_path/"original")
    wrong = simion.read_flight(work, mother, (ObservationPlane("x", (.005, 0, 0), normal=(1, 0, 0)),))
    write_observations(folder, mother, wrong, attempt=work.name)
    restored = extract(work, mother, requested, tracer=simion)
    assert restored.planes == requested and restored.particle_id.tolist() == [17]
    monkeypatch.setattr("msdesign.adapters.simion.trajectories.read_trajectories",
                        lambda *_: pytest.fail("unexpected CSV read"))
    before = set(folder.parent.iterdir())
    with pytest.raises(ValueError, match="母群"):
        extract(work, replace(mother, time_s=mother.time_s + 5e-6), requested, tracer=simion)
    assert set(folder.parent.iterdir()) == before
    np.testing.assert_array_equal(extract(work, mother, requested, tracer=simion).time_s, obs.time_s)


def test_native_rejects_conflicting_same_time_and_missing_completion(tmp_path):
    write_raw(tmp_path, [
        ("birth", 1, 0, 1, 1), ("step", 1, 2, 2, 1), ("duration", 1, 2, 3, 1),
        ("birth", 2, 0, 0, 0), ("duration", 2, 2, 0, 0),
    ])
    with pytest.raises(ValueError, match="同一时刻"):
        simion.read_trajectories(tmp_path, source())
    path = tmp_path / "trajectory.csv"
    records = list(csv.reader(path.read_text().splitlines()))
    records[3][3] = records[2][3]
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows([*row, rf] for row, rf in
                                      zip(records, ["rf_voltage_v", 0, 1, 2, 0, 0], strict=True))
    with pytest.raises(ValueError, match="RF"):
        simion.read_trajectories(tmp_path, source())
    (tmp_path / "fly_completed").unlink()
    with pytest.raises(FileNotFoundError):
        simion.read_trajectories(tmp_path, source())


def test_rf_wire_holds_native_birth_zero_and_absolute_clock_config(tmp_path):
    seed = tmp_path / "seed.iob"
    seed.write_bytes(b"seed")
    carrier = tmp_path / "basis.pa"
    carrier.write_bytes(b"ordinary PA")
    rf = RFDrive(70., 1.1e6, .25, .07e-6)
    mother = source()
    settings = dict(seed_iob=seed, carrier_pa=carrier, source=mother, duration_s=1e-5,
                    max_step_s=2e-9, rf=rf)
    stopped = dict(settings, rf=replace(rf, stop_s=5e-6))
    with pytest.raises(ValueError, match="连续射频"):
        simion.flight_key(sys.executable, **stopped)
    with pytest.raises(ValueError, match="连续射频"):
        simion.flight_command(sys.executable, tmp_path, **stopped)
    assert not (tmp_path / "carrier").exists()
    settings["rf"] = replace(rf, polarity=-1)
    cmd = simion.flight_command(sys.executable, tmp_path, **settings)
    assert cmd[-2:] == [(tmp_path / "launch.lua").as_posix(), (tmp_path / "config.lua").as_posix()]
    assert (tmp_path / "run.fly2").read_text().count("tob=0") == len(mother.particle_id)
    config = (tmp_path / "config.lua").read_text()
    assert config.splitlines()[0] == birth_binding(mother)
    assert '["births"]={2,3}' in config
    assert '["waveform"]="sine"' in config
    assert '["phase"]=0.25' in config
    assert '["amplitude"]=-70' in config
    assert 'ion_dvoltsx_gu' in (tmp_path / "run.lua").read_text()
    plane = ObservationPlane("cross", (.001, 0, 0), normal=(1, 0, 0))
    initial_key = simion.flight_key(sys.executable, planes=(plane,), **settings)
    shorter = dict(settings, max_step_s=1e-9)
    assert simion.flight_key(sys.executable, planes=(plane,), **shorter) != initial_key
    seed.write_bytes(b"different seed")
    assert simion.flight_key(sys.executable, planes=(plane,), **settings) != initial_key
    working_pa = tmp_path / "carrier" / "carrier.pa"
    assert working_pa.read_bytes() == b"ordinary PA"
    working_pa.write_bytes(b"private write")
    assert carrier.read_bytes() == b"ordinary PA"

def test_flight_inputs_follow_all_bytes(tmp_path):
    from msdesign.store.assets import _products
    root = tmp_path
    (root/"field.pa").write_bytes(b"prepared")
    (root/"field.pa-surf").write_bytes(b"fractional")
    assert set(_products(root, "prepare")) == {"field.pa", "field.pa-surf"}
    settings = dict(seed_iob=root/"one.iob",carrier_pa=root/"world.pa",
                    source=source(),planes=[],static_terms=((root/"unit.pa",40.),))
    paths = [root/name for name in ("one.iob","world.pa","world.pa-surf","unit.pa",
                                   "region.pa0","region.pa1","region.pa2","mask.pa")]
    for path in paths:
        path.write_bytes(b"old")
    settings.update(regions=[dict(path=paths[4],volts=[1.,2.],boundary=paths[-1])])
    def key():
        return simion.flight_key(sys.executable,**settings)
    settings["origin_m"] = np.array([.123456781, 0., 0.])
    settings["probes_m"] = np.zeros((400,3))
    before = key()
    with np.printoptions(precision=1, threshold=3):
        assert key() == before
    settings["origin_m"][0] = .123456784
    assert key() != before
    before = key()
    settings["probes_m"][200,1] = .005
    assert key() != before
    before = key()
    for path in paths:
        path.write_bytes(b"new")
        assert key()!=before, path
        path.write_bytes(b"old")
        assert key()==before
