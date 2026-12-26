import json
import struct
from dataclasses import replace
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from msdesign.adapters import simion
from msdesign.adapters.simion.inputs import birth_binding
from msdesign.analysis.beam.passage import transmission
from msdesign.fields.drive import RFDrive
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.store.assets import Inputs, fingerprint
from msdesign.tracing.motion import MotionOrigin, SampledTrack
from msdesign.tracing.observations import Recording
from msdesign.tracing.terminal import StopReason, TrackEnd


def source():
    return ParticleRelease(species=ion(100., 1), particle_id=[17, 83], weight=[1., 3.],
                            time_s=[2e-6, 3e-6], position_m=[[.001, 0., 0.], [0., 0., 0.]],
                            velocity_m_s=[[1000., 0., 0.], [0., 0., 0.]])


def write_raw(work, rows):
    (work / "config.lua").write_text(birth_binding(source()) + "\nreturn {}\n")
    (work / "fly_started").write_bytes(b"started\n")
    (work / "fly_completed").write_bytes(b"completed\n")
    with (work / "trajectory.jsonl").open("w", newline="") as stream:
        def row(values):
            stream.write(json.dumps(values)+"\n")
        row("kind ion tof_us x_mm y_mm z_mm vx_mm_us vy_mm_us vz_mm_us instance splat".split())
        for kind, ion, t, x, vx, *splat in rows:
            row([kind, ion, t, x, 0, 0, vx, 0, 0, 1, *(splat or [0])])


def test_managed_extraction_is_one_independent_pair_not_a_second_flight(tmp_path):
    from msdesign.adapters.simion import trajectories
    from msdesign.compute.flight import extract, preview_extraction, read_recorded, read_motion
    from msdesign.execution import Run
    from msdesign.invocations.operation import Evidence, Files, Operation
    from msdesign.store.index import batch_id
    from msdesign.store.results import Reference, derived, inventory

    run = Run(tmp_path)
    def prepare(work):
        write_raw(work, [("birth", 1, 0, 1, 1), ("duration", 1, 2, 3, 1),
                         ("birth", 2, 0, 0, 0), ("duration", 2, 2, 0, 0)])
        return [sys.executable, "-c", "pass"]

    names = ("config.lua", "trajectory.jsonl", "fly_started", "fly_completed")
    work = run.submit(Operation(method="fixture", kind="read", key="fixture", exclusive=(),
                                check_inputs=lambda: None, prepare=prepare, observe=lambda *_: Evidence(True),
                                collect=lambda _: Files(names, outputs=(("motion", None, names),))))
    plane = ObservationPlane("x", (.002, 0, 0), normal=(1, 0, 0))
    for bracket in (None, None, 3e-6):
        observed = extract(work, source(), [plane], reader=trajectories, max_bracket_s=bracket)
        assert observed.particle_id.tolist() == [17] and len(observed.ends) == 2
    parent = Reference(batch_id(tmp_path), work.name, "motion")
    records = inventory(tmp_path, derived(tmp_path, parent), verify=True)
    assert run.reservations == (work.name,) and len(records) == len({r.method for r in records}) == 2
    assert all(r.sources == (parent,) and len(r.files) == 2
               and all(f.status == "verified" for f in r.files) for r in records)
    second = replace(plane, name="upstream", center_m=(.0015, 0., 0.))
    far = replace(plane, name="outside", center_m=(.05, 0., 0.))
    ordered = (second, plane, far)
    assert preview_extraction(work, ordered, reader=trajectories)[1] == (second, far)
    joined = extract(work, source(), ordered, reader=trajectories)
    assert joined.plane_index.tolist() == [0, 1] and joined.planes == ordered
    assert extract(work, source(), (far, second), reader=trajectories).plane_index.tolist() == [1]
    third = replace(second, name="near", center_m=(.00125, 0., 0.))
    fourth = replace(plane, name="downstream", center_m=(.0025, 0., 0.))
    original_order = extract(work, source(), (third, fourth), reader=trajectories)
    reversed_order = extract(work, source(), (fourth, third), reader=trajectories)
    assert reversed_order.plane_index.tolist() == [0, 1]
    np.testing.assert_array_equal(reversed_order.time_s, original_order.time_s[::-1])
    assert extract(work, source(), (), reader=trajectories).ends == joined.ends
    assert len(derived(tmp_path, parent)) == 4
    ref = Reference(parent.batch, next(r.producer for r in records if r.method == trajectories.EXTRACTION_METHOD),
                    "observations")
    with pytest.raises(ValueError, match="coverage"):
        read_motion(tmp_path, parent, source(), reader=trajectories)
    (work/"trajectory.jsonl").unlink()
    assert read_recorded(tmp_path, [ref, ref], planes=[plane]).particle_id.tolist() == [17]
    with pytest.raises(ValueError, match="Missing observation planes"):
        read_recorded(tmp_path, ref, planes=[far])
    event_table = next(f.path for r in records if r.producer == ref.producer for f in r.files
                       if f.path.name == "events.parquet")
    old = event_table.rename(event_table.with_suffix(".offline"))
    ends = ref._replace(output="ends")
    assert read_recorded(tmp_path, ends).ends == joined.ends
    with pytest.raises(ValueError, match="independent ends"):
        read_recorded(tmp_path, ends, planes=[plane])
    with pytest.raises(ValueError, match="unverified"):
        read_recorded(tmp_path, ref, planes=[plane])
    old.rename(event_table)
    with pytest.raises(ValueError, match="trials"):
        joined.assemble(ordered, [joined, replace(joined, origin=MotionOrigin(source(), "other"))])
    # A syntactically valid pair copied over the current version still loses its physical binding.
    original = next(r.files[0].path for r in records if r.method == trajectories.EXTRACTION_METHOD)
    previous = original.rename(original.with_suffix(".previous"))
    original.write_bytes(previous.read_bytes())
    with pytest.raises(ValueError, match="unverified"):
        extract(work, source(), [plane], reader=trajectories)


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
    with pytest.raises(ValueError, match="Accepted fields"):
        tracks.readings(17, condition="crossing")
    values = tuple(np.full_like(t.position_m, i) for i, t in enumerate(tracks.tracks))
    native = replace(tracks, accepted_fields_v_m=values)
    row = native.readings(83, condition="crossing")
    assert row.source == "integration" and np.all(row.values == 1.)
    np.testing.assert_array_equal(row.time_s, tracks.tracks[1].time_s)
    with pytest.raises(ValueError):
        native.readings(2, condition="crossing")
    from research.rf_drive_scan.run import _clock_error

    def recorded(drive):
        for t in tracks.tracks[0].time_s:
            v = drive.voltage_v(t)
            yield SimpleNamespace(particle_id=17, time_s=t, voltages_v={("rf_quad","even"):v, ("rf_quad","odd"):-v})

    resolved = RFDrive(70., .25e6)
    assert _clock_error(recorded(resolved), resolved, 1e-6, [17]) == 0.
    with pytest.raises(ValueError, match="(?i)per particle"):
        _clock_error(recorded(resolved), resolved, 1e-6, [17, 83])
    partial = list(recorded(resolved))
    partial[0].particle_id = 83
    with pytest.raises(ValueError, match="(?i)both peaks"):
        _clock_error(partial, resolved, 1e-6, [17, 83])
    with pytest.raises(ValueError, match="(?i)specified clock"):
        _clock_error(recorded(resolved), replace(resolved, polarity=-1), 1e-6, [17])
    zero_crossings = RFDrive(70., 1e6)
    with pytest.raises(ValueError, match="(?i)both peaks"):
        _clock_error(recorded(zero_crossings), zero_crossings, 1e-9, [17])
    other = replace(mother, particle_id=[2**53, 2**53 + 1])
    with pytest.raises(ValueError, match="(?i)slot"):
        simion.read_trajectories(tmp_path, other)
    with pytest.raises(ValueError, match="(?i)population"):
        simion.read_flight(tmp_path, other, (plane,), tracks=tracks)
    with pytest.raises(ValueError, match="(?i)birth row order"):
        replace(tracks, tracks=tracks.tracks[::-1])
    obs = simion.read_flight(tmp_path, mother, (plane,), tracks=tracks)
    report = obs.select(plane=plane, direction=1)
    assert transmission(mother, report) == .25
    assert all(e.reason is StopReason.DURATION and e.loss is None for e in obs.ends)
    np.testing.assert_array_equal(report.particle_id, [17])
    np.testing.assert_allclose(report.time_s, [6.5e-6], rtol=0., atol=1e-16)
    assert obs.select(plane=plane, direction=-1).particle_id.size == 0
    (tmp_path / "config.lua").write_text("return {}\n")
    with pytest.raises(ValueError, match="(?i)slot"):
        simion.read_trajectories(tmp_path, mother)
    (tmp_path / "config.lua").write_text(birth_binding(other) + "\nreturn {}\n")
    assert [t.particle_id for t in simion.read_trajectories(tmp_path, other).tracks] == [2**53, 2**53 + 1]


def test_oblique_rectangle_preserves_orientation_and_crossing_direction(tmp_path):
    from msdesign.geometry.placement import Placement
    from msdesign.store.codecs.observations import read_observations, write_observations

    pose = Placement([[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]], [.1, -.02, .04])
    local = ObservationPlane.axial("slot", 0., half_widths_m=(.002, .0005))
    plane = local.placed(pose, instance="tilt")
    assert plane.in_aperture(pose.position([.001, 0, 0]))
    assert not plane.in_aperture(pose.position([0, .001, 0]))
    assert plane.scaled(.5, origin_m=plane.center_m).center_m == plane.center_m
    with pytest.raises(ValueError, match="(?i)orthogonal"):
        replace(plane, width_axis=plane.normal)
    with pytest.raises(ValueError, match="(?i)unit"):
        replace(plane, normal=(0., 0., 2.))
    # The crossing is forward along the authored normal, despite negative world z speed.
    point = pose.position([.001, 0, 0])
    v = np.array([2., 0., -1.])
    beam = ParticleRelease(ion(100, 1), [17], [1.], [0.], [point-.001*v], [v])
    track = SampledTrack([0., .002], [point-.001*v, point+.001*v], [v, v],
                         TrackEnd(17, StopReason.DURATION, complete=True, stop_s=.002), origin=MotionOrigin(beam))
    rotated = replace(plane, instance="other", width_axis=(0, 1, 0))
    obs = simion.read_flight(tmp_path, beam, (plane, rotated), tracks=simion.FlightTracks(tmp_path, beam, (track,)))
    assert obs.direction.tolist() == [1] and obs.plane_index.tolist() == [0]
    assert obs.time_s[0] == pytest.approx(.001)
    with pytest.raises(ValueError, match="(?i)ambiguous plane"):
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
    from msdesign.compute.flight import Flight, extract, trace
    from msdesign.invocations.operation import Submission
    from msdesign.adapters.simion import trajectories as reader
    from msdesign.store.codecs.observations import write_observations
    work = tmp_path / "attempt"
    work.mkdir()
    for name in ("config.lua", "trajectory.jsonl", "fly_started", "fly_completed"):
        (tmp_path/name).rename(work/name)
    mother = source()
    requested = (ObservationPlane("x", (.0015, 0, 0), normal=(1, 0, 0)),)
    obs = extract(work, mother, requested, reader=reader)
    assert obs.ends[0].last == track.end.last and obs.ends[0].stop_s is None
    folder, = (tmp_path/"observations").iterdir()
    folder.rename(tmp_path/"original")
    wrong = simion.read_flight(work, mother, (ObservationPlane("x", (.005, 0, 0), normal=(1, 0, 0)),))
    write_observations(folder, mother, wrong, attempt=work.name)
    restored = extract(work, mother, requested, reader=reader)
    assert restored.planes == requested and restored.particle_id.tolist() == [17]
    with monkeypatch.context() as guard:
        guard.setattr("msdesign.store.codecs.observations.read_matching", lambda *_: pytest.fail("Read event rows"))
        assert extract(work, mother, (), reader=reader).ends == restored.ends
    keys = []
    def published(op, **kwargs):
        assert op.kind == "fly"
        keys.append(op.key)
        return work
    inputs = SimpleNamespace(identify=lambda _: "test")
    (tmp_path/"seed.iob").write_bytes(b"fixture")
    (tmp_path/"field.pa").write_bytes(b"fixture")
    fixed = dict(method=simion.fly, reader=reader, executable=sys.executable, namespace="test", seed_iob=tmp_path/"seed.iob",
                 carrier_pa=tmp_path/"field.pa", duration_s=2e-6, max_step_s=1e-8)
    with pytest.raises(ValueError):
        trace(mother, scope=Submission("read", inputs, published), planes=requested, **fixed)
    with pytest.raises(ValueError, match="bracket"):
        trace(mother, scope=Submission("fly", inputs, published), planes=requested, max_bracket_s=0., **fixed)
    for keep, tracks in ((Recording(), False), (Recording(requested), True)):
        with pytest.raises(ValueError, match="declared recording"):
            trace(mother, scope=Submission("fly", inputs, published), planes=requested,
                  recording=keep, with_tracks=tracks, **fixed)
    assert not keys
    trajectories = simion.read_trajectories(work, mother, trial=work.name)
    loaded = []
    def read_once(*args, trial):
        assert trial == work.name
        loaded.append(args)
        return trajectories
    monkeypatch.setattr(reader, "read_trajectories", read_once)
    changed = trace(mother, scope=Submission("fly", inputs, published), planes=(edge,), with_tracks=True,
                    max_bracket_s=1e-5, **fixed)
    existing = trace(mother, scope=Submission("fly", inputs, published), planes=requested, **fixed)
    assert isinstance(changed, Flight) and isinstance(existing, Flight)
    assert changed.tracks is trajectories and existing.tracks is None and len(loaded) == 1
    assert changed.observation.origin is trajectories.tracks[0].origin
    existing.observation.origin.require_same(changed.observation.origin)
    with pytest.raises(ValueError, match="(?i)trial"):
        write_observations(tmp_path/"mismatch", mother, existing.observation, attempt="another")
    assert keys[0] == keys[1] and existing.observation.planes == requested
    before = set(folder.parent.iterdir())
    signed = replace(mother, velocity_m_s=np.copysign(mother.velocity_m_s, [[1., -1., 1.]]))
    assert signed.shifted(velocity_m_s=(0., 0., 0.), time_s=0.) is signed
    assert signed.birth_digest != mother.birth_digest
    np.testing.assert_array_equal(mother.matching_rows(signed), [0, 1])
    for other in (signed, replace(mother, time_s=mother.time_s + 5e-6)):
        with pytest.raises(ValueError, match="(?i)population"):
            extract(work, other, requested, reader=reader)
    assert set(folder.parent.iterdir()) == before
    np.testing.assert_array_equal(extract(work, mother, requested, reader=reader).time_s, obs.time_s)
    monkeypatch.setattr(reader, "observe_tracks", lambda *a, **kw: obs.select(plane="x", direction=1))
    with pytest.raises(ValueError, match="(?i)coverage"):
        extract(work, mother, wrong.planes, reader=reader)
    assert set(folder.parent.iterdir()) == before


def test_native_rejects_conflicting_same_time_and_missing_completion(tmp_path):
    write_raw(tmp_path, [
        ("birth", 1, 0, 1, 1), ("step", 1, 2, 2, 1), ("duration", 1, 2, 3, 1),
        ("birth", 2, 0, 0, 0), ("duration", 2, 2, 0, 0),
    ])
    with pytest.raises(ValueError, match="(?i)simultaneous"):
        simion.read_trajectories(tmp_path, source())
    path = tmp_path / "trajectory.jsonl"
    records = list(map(json.loads, path.read_text().splitlines()))
    records[1][1] = 1.5
    path.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="(?i)trajector"):
        simion.read_trajectories(tmp_path, source())
    (tmp_path / "fly_completed").unlink()
    with pytest.raises(FileNotFoundError):
        simion.read_trajectories(tmp_path, source())


def test_hs1_scope_readback_and_witnessed_jump(tmp_path):
    from msdesign.adapters.gas import ElasticBath
    from msdesign.adapters.simion.gas import HS1
    from msdesign.physics import ATOMIC_MASS_KG, Species
    from msdesign.physics.collisions.rates import Channel
    from msdesign.physics.gas import Gas

    n = Species("N2", 28*ATOMIC_MASS_KG, 0)
    bath = ElasticBath(Gas.ideal(n, 1, 300, (100, 0, 0)),
                       Channel("example", source().species, n, "elastic", 2.27e-18))
    with pytest.raises(ValueError, match="(?i)constant"):
        replace(bath, channel=replace(bath.channel, area_m2=lambda e: 1e-18))
    path = tmp_path/"hs1.lua"
    path.write_text("return {}")
    hs1 = HS1(bath, path, sample_group="cool", seed=5, steps_per_mfp=20)
    with pytest.raises(ValueError, match="(?i)version"):
        hs1.bind(source())
    from msdesign.adapters.simion.gas import _profile, _streams, ranecu
    from msdesign.fields.gas import AxialGas
    group = source()
    profile = AxialGas("x", (0., .001), (bath.gas, Gas.ideal(n, .2, 300)), "linear")
    knobs = replace(hs1, bath=replace(bath, gas=profile)).settings(group)
    assert knobs["_gas_x2_mm"] == 1 and knobs["_pressure2_pa"] == pytest.approx(.2)
    assert "ion_px_mm" in _profile(profile) and "_vx2_gas_mmusec" in _profile(profile)
    # Prepared stream rows follow stable IDs across reordering and batching.
    first, second = _streams(group, hs1).splitlines()[1:3]
    assert _streams(group.batch(group.particle_id[::-1]), hs1).splitlines()[1:3] == [
        second+",", first.rstrip(",")]
    assert second in _streams(group.batch(group.particle_id[1:]), hs1)
    assert second not in _streams(group, replace(hs1, sample_group="other"))
    params = dict(seed=5, process="first-event", sample_group="cool")
    draws = ranecu(group, **params)
    assert "math.random" not in draws and "streams[ion_number]" in draws
    assert draws.splitlines()[2] == ranecu(group.batch(group.particle_id[1:]), **params).splitlines()[1]
    assert draws != ranecu(group, **dict(params, process="scattering"))
    cold = replace(hs1, bath=replace(bath, gas=Gas.ideal(n, 6, 3)), steps_per_mfp=40)
    moving = replace(group, velocity_m_s=[[1100., 0, 0]]*2)
    limit_us = float(_streams(moving, cold).splitlines()[1].rstrip("},").split(",")[-1])
    assert 0 < limit_us < 1e6/(40*1100*cold.bath.gas.density_m3*bath.channel.area_m2)
    mixed = replace(bath, gas=AxialGas("x", (0.,), (bath.gas, replace(bath.gas, density_m3=bath.gas.density_m3/2)), "step"))
    across = replace(moving, position_m=[[-.001, 0, 0], [0, 0, 0]])
    left, right = mixed.birth_rates_s_inv(across)
    assert left == 2*right
    for axis in [(-1., 0., 0.), (-.6, .8, 0.)]:
        oriented = replace(mixed, gas=replace(mixed.gas, axis=axis))
        assert tuple(oriented.birth_rates_s_inv(across)) == (right, right)
        visible = replace(hs1, bath=oriented).settings(group)
        assert tuple(visible[f"_gas_n{a}"] for a in "xyz") == axis
        code = _profile(oriented.gas)
        assert all(f"adjustable _gas_n{a} = 0" in code and f"ion_p{a}_mm*_gas_n{a}" in code for a in "xyz")
        assert visible["_gas_s1_mm"] == 0 and "if x < (_gas_s1_mm-" in code and "math.abs(ion_px_mm)" in code
    front = replace(bath, gas=AxialGas("x", (0.,), (Gas.ideal(n, 0, 300), bath.gas), "step"))
    vacuum, dense = _streams(across, replace(hs1, bath=front)).splitlines()[1:3]
    assert "nil" in vacuum and "nil" not in dense
    cfg = hs1.settings(source())
    assert (cfg["_gas_mass_amu"], cfg["_temperature_k"], cfg["_vx_bar_gas_mmusec"],
            cfg["_random_seed"]) == (28, 300, .1, 5)

    def read(cutoff, mass=28):
        write_raw(tmp_path, [
            ("birth", 1, 0, 1, 1), ("incident", 1, 1, 2, 1), ("step", 1, 1, 2, -1),
            ("step", 1, 2, 1, -1), ("duration", 1, cutoff, 1, -1),
            ("birth", 2, 0, 0, 0), ("step", 2, 2, 0, 0), ("duration", 2, 2, 0, 0)])
        meta = dict(hs1=cfg, scale=1, origin_m=[0]*3, duration_s=2e-6, guard=True)
        (tmp_path/"config.lua").write_text(birth_binding(group)+"\n-- msdesign terminal "+json.dumps(meta))
        data = dict(hs1=dict(cfg, _gas_mass_amu=mass), ends=[[1, cutoff, 1, 0], [2, 2, 1, 0]],
                    pitch_mm=[1]*3, shape=[5]*3)
        (tmp_path/"terminal.json").write_text(json.dumps(data))
        return simion.read_trajectories(tmp_path, group).tracks

    cutoff = np.nextafter(2., 0.)
    first, other = read(cutoff)
    assert first.has_jumps and not other.has_jumps
    assert first.velocity_m_s[:, 0].tolist() == [1000, 1000, -1000, -1000]
    with pytest.raises(ValueError, match="(?i)matching native step"):
        read(np.nextafter(cutoff, 0.))
    with pytest.raises(ValueError, match="HS1"):
        read(cutoff, mass=4)


def test_native_particle_settings_and_effective_adjustables(tmp_path):
    seed = tmp_path / "seed.iob"
    seed.write_bytes(b"seed")
    carrier = tmp_path / "basis.pa"
    carrier.write_bytes(b"ordinary PA")
    rf = RFDrive(70., 1.1e6, .25, .07e-6)
    mother = source()
    settings = dict(seed_iob=seed, carrier_pa=carrier, source=mother, duration_s=1e-5,
                    max_step_s=2e-9)
    from msdesign.adapters.simion.requests import flight_request
    with pytest.raises(ValueError, match="(?i)physical electrodes"):
        flight_request(Inputs(), executable=sys.executable, namespace="test", rf=rf, **settings)
    cmd = _flight_request(**settings).prepare(tmp_path)
    assert cmd[1:6] == ["--quiet", "--nogui", "--noprompt", "--num-threads=1", "lua"]
    assert cmd[-3:-1] == [(tmp_path / "launch.lua").as_posix(), (tmp_path / "config.lua").as_posix()]
    fly = (tmp_path / "run.fly2").read_text()
    assert fly.count("cwf=1,") == len(mother.particle_id)
    assert "tob=2," in fly and "tob=3," in fly and "velocity=vector(1,0,0)" in fly
    config = (tmp_path / "config.lua").read_text()
    assert config.splitlines()[0] == birth_binding(mother)
    assert tmp_path.as_posix() not in config and cmd[-1] == settings["seed_iob"].as_posix()
    assert '["births"]' not in config and '["velocities"]' not in config
    program = (tmp_path / "run.lua").read_text()
    assert "ion_cwf == 1" in program and "sim_repulsion == 'none'" in program
    assert "rf_voltage" not in program and "ion_dvoltsx_gu *" not in program
    assert "sim_trajectory_image_control = 1" in program
    assert "--retain-trajectories" not in (tmp_path / "launch.lua").read_text()
    assert "ion_vz_mm =" not in program and "ion_time_of_flight-ion_time_of_birth" in program
    assert "integrate_static" not in program and "segment.fast_adjust" not in program
    plane = ObservationPlane("cross", (.001, 0, 0), normal=(1, 0, 0))
    with pytest.raises(ValueError, match="(?i)Offline planes"):
        _flight_request(planes=(plane,), **settings).key
    initial_key = _flight_request(**settings).key
    rate = replace(mother, weight_kind="rate", weight_basis="measured flux")
    assert _flight_request(**dict(settings, source=rate)).key != initial_key
    with pytest.raises(ValueError, match="(?i)single-species"):
        flight_request(None, [mother, rate], executable=sys.executable, namespace="sample")
    shorter = dict(settings, max_step_s=1e-9)
    assert _flight_request(**shorter).key != initial_key
    seed.write_bytes(b"different seed")
    assert _flight_request(**settings).key != initial_key
    working_pa = tmp_path / "carrier.pa"
    assert working_pa.read_bytes() == b"ordinary PA"
    working_pa.write_bytes(b"private write")
    assert carrier.read_bytes() == b"ordinary PA"


def _flight_request(**settings):
    return simion.flight_request(Inputs(), executable=sys.executable, namespace="test", **settings)


def test_common_experiment_cutoff_preserves_per_particle_births(tmp_path):
    settings = flight_settings(tmp_path)
    op = _flight_request(**settings, common_stop=True)
    assert op.key != _flight_request(**settings).key
    with pytest.raises(ValueError, match="common experiment cutoff"):
        _flight_request(**dict(settings, duration_s=1e-6), common_stop=True)
    op.prepare(tmp_path)
    assert "adjustable _experiment_stop_us = 10" in (tmp_path/"run.lua").read_text()
    header = (tmp_path/"config.lua").read_text().splitlines()[1]
    cfg = json.loads(header.removeprefix("-- msdesign terminal "))
    cfg.pop("native_births")
    assert cfg["stop_s"] == pytest.approx(10e-6)

    def read(last):
        write_raw(tmp_path, [(kind, i, t, x+t*vx, vx)
                             for i, x, vx, dt in ((1, 1, 1, 8), (2, 0, 0, last))
                             for kind, t in (("birth", 0), ("step", dt), ("duration", dt))])
        (tmp_path/"config.lua").write_text(birth_binding(source())+"\n-- msdesign terminal "+json.dumps(cfg))
        data = dict(shape=[16]*3, pitch_mm=[1]*3, ends=[[1, 8, 1, None], [2, last, 1, None]])
        (tmp_path/"terminal.json").write_text(json.dumps(data))
        return simion.read_trajectories(tmp_path, source()).tracks

    assert [t.end.stop_s for t in read(7)] == pytest.approx([10e-6, 10e-6])
    with pytest.raises(ValueError, match="cutoff evidence"):
        read(8)


def flight_settings(tmp_path):
    pa = tmp_path/"field.pa0"
    (tmp_path/"field.json").write_text(json.dumps({"groups": [["A","g"],["B","g"]], "owners": []}))
    for ext in (".pa#", ".pa0", ".pa1", ".pa2", ".pa-surf", ".iob"):
        pa.with_suffix(ext).write_bytes(b"fixture")
    settings = dict(seed_iob=pa.with_suffix(".iob"), carrier_pa=pa, source=source(),
                    max_step_s=1e-8, duration_s=8e-6, voltages_v={("B","g"): 0., ("A","g"): 40.})
    return settings


def test_contact_control_requires_unforced_motion_and_preserves_a_native_stop(tmp_path):
    from msdesign.geometry.electrodes import Body, Electrode
    from msdesign.geometry.layout import Instance, Layout
    from msdesign.geometry.placement import Placement
    from msdesign.geometry.solids import Cylinder
    from msdesign.tracing.contacts import ballistic_entries
    from msdesign.tracing.terminal import Attribution

    pose = Placement(translation_m=(.0035, 0., -.001))
    rod = Electrode(Body("rod", Cylinder(.0005, .002)), "g")
    geometry = Layout("pair", (Instance("A", pose, electrodes=(rod,)),)).electrode_geometry
    hit, miss = ballistic_entries(source(), geometry, 8e-6)
    assert hit[1] == ("A", "rod") and miss is None
    assert hit[0] == pytest.approx(2e-6) and hit[2] == pytest.approx((.003, 0., 0.))
    with pytest.raises(ValueError, match="(?i)zero DC"):
        simion.flight_request(Inputs(), executable=sys.executable, namespace="test",
                              ballistic_geometry=geometry, **flight_settings(tmp_path))
    with pytest.raises(ValueError, match="(?i)joint geometry"):
        simion.flight_request(Inputs(), executable=sys.executable, namespace="test",
                              collision_pas=(tmp_path/"whole.pa#",), **flight_settings(tmp_path))

    def run(kind, at, splat=0):
        write_raw(tmp_path, [
            ("birth", 1, 0, 1, 1), ("step", 1, at, 1+at, 1, splat), (kind, 1, at, 1+at, 1, splat),
            ("birth", 2, 0, 0, 0), ("step", 2, 8, 0, 0), ("duration", 2, 8, 0, 0),
        ])
        cfg = dict(origin_m=[0.]*3, duration_s=8e-6, guard=True, ballistic=[hit, None])
        (tmp_path/"config.lua").write_text(birth_binding(source())+"\n-- msdesign terminal "+json.dumps(cfg))
        data = dict(shape=[10]*3, pitch_mm=[1]*3, ends=[[1,at,1,None],[2,8,1,None]])
        (tmp_path/"terminal.json").write_text(json.dumps(data))
        return simion.read_flight(tmp_path, source(), ()).end_for(17)

    assert run("controlled", 2).boundary.basis is Attribution.CONTROL
    assert run("controlled", 2-1e-14).boundary.basis is Attribution.CONTROL
    with pytest.raises(ValueError, match="(?i)predicted first contact"):
        run("controlled", 2-1e-9)
    with pytest.raises(ValueError, match="(?i)predicted first contact"):
        run("controlled", 1)
    early = run("terminal", 1, -1)
    assert early.last.position_m[0] == .002 and early.boundary.basis is Attribution.UNKNOWN


def test_magnetic_map_has_independent_identity_and_no_filled_nodes(tmp_path):
    from msdesign.fields.response import GridDomain
    from msdesign.geometry.placement import Placement
    data = np.ones((2,2,2,3))
    field = GridDomain("measured", [[-1., 1.]]*3, magnetic_t=data)
    settings = flight_settings(tmp_path)
    def request(magnet):
        return simion.flight_request(Inputs(), executable=sys.executable, namespace="test",
                                      magnetic_field=magnet, **settings)

    original = request(field)
    assert request(field).key == original.key
    assert request(replace(field, placement=Placement(translation_m=[.1,0,0]))).key != original.key
    data[0,0,0,0] = np.nan
    with pytest.raises(ValueError, match="(?i)complete"):
        request(replace(field, magnetic_t=data))
    work = tmp_path/"flight"
    work.mkdir()
    request(field).prepare(work)
    assert '["local_t"]' in (work/"config.lua").read_text()


def test_recording_coverage_and_protected_family(tmp_path):
    options = dict(flight_settings(tmp_path), executable=sys.executable, namespace="compact")
    plane = ObservationPlane.axial("p", .001)
    rec = Recording((plane,), (17,), ((2.e-6, 4.e-6),))
    assert rec.covers(Recording(windows_s=((3.e-6, 4.e-6),)))
    assert not rec.covers(Recording(particle_ids=(83,)))
    with pytest.raises(ValueError):
        Recording((plane, plane))
    full = simion.flight_request(Inputs(), **options)
    compact = simion.flight_request(Inputs(), recording=rec, **options)
    assert compact.coverage[0] == full.key and compact.key != full.key
    tilted = replace(plane, normal=(1e-7, 0., 1.))
    assert simion.flight_request(Inputs(), recording=Recording((tilted,)), **options).key == full.key
    stage = tmp_path/"first"
    stage.mkdir()
    compact.prepare(stage)
    assert compact.coverage[1](stage)
    assert not simion.flight_request(Inputs(), recording=Recording(particle_ids=(83,)), **options).coverage[1](stage)
    (stage/"run.iob").write_bytes(b"installed")
    managed = SimpleNamespace(identify=fingerprint, production=lambda p, _: "first" if p.parent == stage else None)
    shared = simion.flight_request(managed, recording=rec, shared_from=stage, **options)
    assert shared.read_only and shared.key == compact.key and shared.growth[0].peak == 0
    managed.production = lambda p, _: "other" if p.name == "run.iob" else "first"
    with pytest.raises(ValueError, match="original workbench"):
        simion.flight_request(managed, recording=rec, shared_from=stage, **options)
    (stage/"carrier.pa3").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Unexpected member"):
        shared.check_inputs()


def test_driven_pa_binds_sample_window_and_pairs_field_callbacks(tmp_path, monkeypatch):
    from msdesign.adapters.simion.voltages import drive_samples
    from msdesign.fields.drive import SampledDrive, StaticDrive
    from msdesign.fields.wiring import Connection, DriveTable, Wiring

    import struct

    settings, inputs = flight_settings(tmp_path), Inputs()
    settings["carrier_pa"].write_bytes(struct.pack("<iidiiiiddd", -2, 1, 1e5, 5, 5, 193, 1600, .25, .25, .25))
    signal = SampledDrive([0, .3e-6, 5e-6], [1, 0, .25], 2e-6, 4, 8, "hold", "reject", 2)
    drives = DriveTable({("A","g"): signal, ("B","g"): StaticDrive(0)})
    dynamic = dict(settings, executable=sys.executable, namespace="test", drives=drives, drive_record=True)
    with pytest.raises(ValueError):
        simion.flight_request(inputs, **dynamic)
    del dynamic["voltages_v"]
    with pytest.raises(ValueError, match="(?i)sample"):
        simion.flight_request(inputs, **dict(dynamic, duration_s=10e-6))
    free = simion.flight_request(inputs, **dynamic)
    probe = dict(dynamic, probes_m=[(0., 0., 0.)], drive_record=False)
    with pytest.raises(ValueError, match="(?i)static probe"):
        simion.flight_request(inputs, **probe)
    # Both panels read zero. Reversing the supply still changes the experiment.
    dc = ("rack", "dc")
    def wired(sign):
        fixed = Wiring({g: Connection(0, {dc: sign}) for g in drives.groups})
        return simion.flight_request(inputs, **dict(probe, drives=fixed.bind({dc: StaticDrive(0)})))
    direct = wired(1)
    assert direct.kind == "fly" and direct.key != wired(-1).key
    plus = tmp_path/"combined"
    plus.mkdir()
    single = flight_settings(plus)
    (plus/"field.pa2").unlink()
    (plus/"field.pa+").write_text("potential_array { scalable_electrodes = {{2, -3}} }")
    box = [[0.]*3, [.001]*3]
    (plus/"field.json").write_text(json.dumps(dict(groups=[["A","g"],["B","g"]], shape=[2]*3,
        pitch_m=[.001]*3, origin_m=[0.]*3, owners=[[i, n, "g", "electrode", *box] for i,n in enumerate("AB", 1)],
        directions=[[list(dc), [2, -3]]])))
    header = struct.pack("<iidiiii", -1, 1, 1.e5, 2, 2, 2, 0)
    (plus/"field.pa#").write_bytes(header+struct.pack("<8d", 200001., 200002., *([0.]*6)))
    (plus/"field.pa1").write_bytes(header+struct.pack("<8d", 2.e5-1.e4*2/3, 210000., *([0.]*6)))
    single.pop("voltages_v")
    link = Wiring({("A","g"): Connection(0, {dc: 2.}), ("B","g"): Connection(0, {dc: -3.})})
    run = plus/"signed"
    run.mkdir()
    _flight_request(**single, drives=link.bind({dc: StaticDrive(5.)})).prepare(run)
    assert '["voltages"]={[1]=-15}' in (run/"config.lua").read_text()
    (plus/"field.pa1").write_bytes(header+struct.pack("<8d", 210000., 210000., *([0.]*6)))
    with pytest.raises(ValueError, match="wiring direction"):
        _flight_request(**single, drives=link.bind({dc: StaticDrive(5.)}))
    same = Wiring({g: Connection(0, {dc: 1.}) for g in drives.groups})
    with pytest.raises(ValueError, match="original fixed wiring"):
        _flight_request(**single, drives=same.bind({dc: StaticDrive(0.)}))
    with pytest.raises(ValueError, match="(?i)workbench"):
        simion.flight_request(inputs, **dynamic, workbench_m=([.002]*3, [.004]*3))
    with pytest.raises(ValueError, match="(?i)budget"):
        simion.flight_request(inputs, **dynamic, max_steps_per_particle=0)
    # Conversion to mm rounds the requested upper z inward by one binary digit.
    dynamic.update(workbench_m=([-.00075, -.002, -.024], [.00425, .003, np.nextafter(.024, 0.)]),
                   origin_m=(0., 0., -.024), max_steps_per_particle=500)
    request = simion.flight_request(inputs, **dynamic)
    assert request.key != free.key
    assert request.key != simion.flight_request(inputs, **dict(dynamic, drive_record=False)).key
    driven = tmp_path/"driven"
    driven.mkdir()
    request.prepare(driven)
    program = (driven/"run.lua").read_text()
    limits = (driven/"config.lua").read_text()
    assert program.index("Fast Adjust 1  A/g") < program.index("Fast Adjust 2  B/g")
    monkeypatch.setattr(DriveTable, "describe", lambda self, k: "Displayed differently")
    assert simion.flight_request(inputs, **dynamic).key == request.key
    assert '["zl"]=-24' in limits and '["zr"]=24' in limits and '["xr"]=4.25' in limits
    assert '["xl"]=-0.75' in limits
    undersized = tmp_path/"undersized"
    undersized.mkdir()
    with pytest.raises(ValueError, match="(?i)Workbench z"):
        smaller = dict(dynamic, workbench_m=([-.002, -.002, -.024], [.003, .003, .023999]))
        simion.flight_request(inputs, **smaller).prepare(undersized)
    assert "Loaded bounds (mm)" in program and "b[axis..'l'], b[axis..'r']" in program
    assert "simion.wb.bounds[key]-value" in program
    assert "adjustable _max_steps_per_particle = 500" in program
    assert all(row.startswith("adjustable _") for row in program.splitlines() if row.startswith("adjustable "))
    assert program.count("function segment.tstep_adjust()") == 1
    assert "sample_table(" in program and "adj_elect01 =" in program and "adj_elect02 =" not in program
    assert "drive_edges = reset_edges()" in program and "drive_row('v',adj_elect[1],adj_elect[2])" in program
    assert "skipped a drive step" in program and "pcall(function() return sim_trajectory_quality" in program
    fake = SimpleNamespace(work=driven, source=settings["source"],
                           tracks=[SimpleNamespace(time_s=[t, t+8e-6]) for t in source().time_s])
    record = driven/"drive.jsonl"
    record.write_text('["v",2,3,4,0]\n["e",2,3,0,1,2,3,0,0,0.4]\n')
    row, = drive_samples(fake)
    assert row.particle_id == 83 and row.voltages_v == {("A","g"): 4, ("B","g"): 0}
    assert row.field_v_m.tolist() == [0,0,400]
    with pytest.raises(ValueError):
        row.field_v_m.setflags(write=True)
    with pytest.raises(TypeError):
        row.voltages_v['A','g'] = 1.
    from msdesign.adapters.simion.voltages import _accepted_fields_v_m
    x, trial_x = .496491940832279, .49649194083227904
    assert x != trial_x and x*1e-3 == trial_x*1e-3
    states = [np.array([[0., 1., 0., 0.]]), np.array([[0., x, 1., 2.]]*2)]
    def accepted():
        return _accepted_fields_v_m(driven, fake.source, states, [2., 3.])
    matching = ('["v",1,2,4,0]\n["e",1,2,1,0,0,3,0,0,0.2]\n' +
                f'["v",2,3,4,0]\n["e",2,3,{x},1,2,3,0,0,0.4]\n')
    trial = f'["v",2,3,4,0]\n["e",2,3,{trial_x},1,2,3,0,0,0.8]\n'
    record.write_text(matching + trial)
    a, b = accepted()
    assert a[0, 2] == 200 and b[:, 2].tolist() == [400, 400]
    record.write_text(matching + matching.replace("0.4]", "0.5]"))
    with pytest.raises(ValueError, match="Conflicting"):
        accepted()
    record.write_text(trial)
    with pytest.raises(ValueError, match="Missing"):
        accepted()
    for invalid in ("", '["v",2,3,4,0]\n["e",2,4,0,1,2,3,0,0,0.4]\n'):
        record.write_text(invalid)
        with pytest.raises(ValueError, match="(?i)callback"):
            list(drive_samples(fake))
    binding, header, cfg = limits.split("\n", 2)
    meta = json.loads(header.removeprefix("-- msdesign terminal "))
    meta["windows"] = [dict(source=name, active_mm=[-1,-1,-1,1,1,hi])
                       for name, hi in (("fine", 2), ("whole", 4))]
    (driven/"config.lua").write_text(binding+"\n-- msdesign terminal "+json.dumps(meta)+"\n"+cfg)
    for slot in (1, 2):
        record.write_text(f'["v",2,3,4,0]\n["e",2,3,0,1,2,3,0,0,0.4,{slot}]\n')
        if slot == 1:
            assert next(drive_samples(fake)).field_source == "fine"
        else:
            with pytest.raises(ValueError, match="(?i)Field PA"):
                list(drive_samples(fake))
    del meta["windows"]
    meta["collision"] = [{"active_mm": [-1,-1,-1,1,1,4]}]
    (driven/"config.lua").write_text(binding+"\n-- msdesign terminal "+json.dumps(meta)+"\n"+cfg)
    with pytest.raises(ValueError, match="(?i)field source"):
        list(drive_samples(fake))  # slot 2 is a mask
    record.write_text('["v",2,3,4,0]\n["e",2,3,0,1,2,3,0,0,0.4,1]\n')
    assert next(drive_samples(fake)).field_source == "carrier"


def test_angular_sector_and_contact_grid_keep_shared_rod_identity():
    from msdesign.adapters.simion.geometry import native_gem
    from msdesign.adapters.simion.grid import owners, project_grid
    from msdesign.components.multipole import AlongPath, Multipole, Segment, Round
    from msdesign.geometry.electrodes import ElectrodeSet
    from msdesign.geometry.extent import Extent

    route = AlongPath.circular(.006, np.pi)
    rods = Multipole(4, .001, Round(.00036), (Segment("", 0., route.line.length_m),), route=route)
    geometry = ElectrodeSet("arc", tuple(("A", e) for e in rods.electrodes))
    args = dict(drives=rods.group_drives("A", RFDrive(23., 2e6)), ideal_grids=(),
                pitch_m=.00025, domain=Extent((-.01, -.003, -.004), (.01, .01, .004)))
    masks = project_grid(geometry, **args)
    with pytest.raises(ValueError, match="deflection"):
        project_grid(geometry, surface="fractional", **args)
    physical = project_grid(geometry, surface="fractional", deflection_m=1e-6, **args)
    assert masks.problem == physical.problem and "revolve_zx" in physical.gem
    origin = np.array(args["domain"].low_m)
    span = args["domain"].high_m - origin
    gem = dict(origin_m=origin, pitch_m=.000125, surface="fractional", ideal_grids=(), deflection_m=1e-6)
    assert native_gem(geometry, extent_m=span, **gem).problem == masks.problem
    assert native_gem(geometry, extent_m=span + [0., .000125, 0.], **gem).problem != masks.problem
    assert any(len(row) == 7 for row in owners(masks.gem))
    assert all(len(row) == 6 for row in owners(physical.gem))
    from msdesign.adapters.simion.ownership import _unanimous, body_gems
    front, back = body_gems(geometry, pitch_m=.00025, extent_m=(.02, .013, .008),
                            origin_m=args["domain"].low_m, ideal_grids=(), surface="fractional",
                            deflection_m=1e-6)
    assert len(front.groups) == 8 and tuple(front.groups) == tuple(reversed(back.groups))
    reflected, _ = body_gems(geometry, pitch_m=.00025, extent_m=(.02, .013, .008),
                             origin_m=args["domain"].low_m, ideal_grids=(), surface="fractional",
                             deflection_m=1e-6, mirror_x=True)
    assert reflected.problem != front.problem and ",planar,x," in reflected.gem
    a, _, b, *_ = front.groups
    same = {a: 1, b: 1}
    assert _unanimous({0: 1}, {0: a}, {0: a}, same) == a
    assert _unanimous({0: 1}, {0: a}, {0: b}, same) is None
    with pytest.raises(ValueError, match="occupancy"):
        _unanimous({0: 1}, {0: a}, {}, same)

    from msdesign.components.multipole import Equipotential
    rods = Multipole(2, .001, Equipotential(.45, .0022, 1e-7), (Segment("", -.004, .004),))
    geometry = ElectrodeSet.local("A", rods.electrodes)
    args.update(domain=Extent((-.004, -.004, -.006), (.004, .004, .006)),
                drives=rods.group_drives("A", RFDrive(28., 2e6)))
    with pytest.raises(ValueError, match="deflection"):
        project_grid(geometry, **args)
    masks = project_grid(geometry, deflection_m=1e-7, **args)
    physical = project_grid(geometry, surface="fractional", deflection_m=1e-6, **args)
    assert masks.problem == physical.problem and "extrude_xy" in physical.gem
    # At x=1 mm the tip is metal but the point at y=0.25 mm lies in vacuum.
    assert masks.nodes[20, 16, 24] and not masks.nodes[20, 17, 24]


def test_joint_grid_projects_only_inside_parent_and_checks_native_slots(tmp_path):
    from msdesign.adapters.simion.grid import grid_problem, project_grid
    from msdesign.adapters.simion.windows import TRANSFER, native_windows, plan_windows
    from msdesign.components.multipole import round_rods
    from msdesign.fields.accuracy import FieldAccuracy, Refinement, Resolution
    from msdesign.geometry.extent import Extent
    from msdesign.geometry.layout import Instance, Layout
    from msdesign.geometry.placement import Placement

    q = round_rods(2, .001, .0005, 0., .002)
    pose = Placement(translation_m=(0., 0., -.001))
    geo = Layout("test", (Instance("Q", pose, electrodes=q.electrodes),)).electrode_geometry
    drives = q.group_drives("Q", RFDrive(1., 1e6))
    domain = Extent((-.003,)*3, (.003,)*3)
    problem = grid_problem(geo, domain, ideal_grids=())
    inner = Extent((-.0005,)*3, (.0005,)*3)
    trusted = Extent((-.001,)*3, (.001,)*3)
    box = Extent((-.002,)*3, (.002,)*3)
    h = (.000125, .000125, .00025)
    accuracy = FieldAccuracy(Resolution.isotropic(.00025), (Refinement(("Q","axis"), inner, Resolution(h)),))
    joint = plan_windows(problem, domain, accuracy, whole="outer", local={})
    assert joint.windows[0].spacing_m == h
    coverage = plan_windows(problem, domain, accuracy, whole="outer", local={"inner":(box, trusted, inner)})
    options = dict(ideal_grids=(), drives=drives, domain=domain, pitch_m=h)
    with pytest.raises(ValueError, match="(?i)reference nodes"):
        project_grid(geo, window=inner, **options)
    local = project_grid(geo, window=box, **options)
    assert local.problem == problem and local.nodes.shape == (33, 33, 17)
    fractional = project_grid(geo, window=box, surface="fractional", **options)
    assert fractional.problem == problem and "surface=fractional" in fractional.gem
    assert "cylinder3d" in fractional.gem and "box3d" not in fractional.gem
    with pytest.raises(ValueError, match="(?i)parent response"):
        simion.basis_request(Inputs(), local, 1e-7, executable=sys.executable, namespace="test")
    arrays = {w.source: tmp_path/(w.source+".pa0") for w in coverage.windows}
    for w in coverage.windows:
        pa = arrays[w.source]
        meta = dict(origin_m=w.computed.low_m, problem=problem, groups=sorted(drives.groups),
                    owners=[[i, "Q", str(i), "electrode", [0.]*3, [.001]*3] for i in (1, 2)])
        if w.source == "inner":
            meta.update(parent=str(arrays["outer"]), transfer=TRANSFER)
        else:
            meta.update(surface="fractional", surface_bytes=4)
            pa.with_suffix(".pa-surf").write_bytes(b"surf")
        shape = np.rint(np.subtract(w.computed.high_m, w.computed.low_m)/w.spacing_m).astype(int)+1
        meta.update(shape=shape.tolist(), pitch_m=w.spacing_m)
        pa.with_suffix(".json").write_text(json.dumps(meta))
        pa.write_bytes(struct.pack("<iidiiiiddd", -2, 1, 1e5, *shape, 1600, *np.multiply(w.spacing_m, 1e3)))
        for ext in (".pa#", ".pa1", ".pa2"):
            pa.with_suffix(ext).write_bytes(b"fixture")
    assert [r["source"] for r in native_windows(coverage, arrays, accuracy)] == ["inner", "outer"]
    def template(slots):
        path = tmp_path/f"slots{slots}.iob"
        path.write_bytes(b"\0".join(f"iob_seed_placeholder_{i:02d}.pa0".encode() for i in range(1, slots+1)))
        return path

    seed = template(2)
    args = dict(executable=sys.executable, namespace="test", drives=drives, source=source(),
                seed_iob=seed, max_step_s=1e-8, duration_s=8e-6)
    with pytest.raises(ValueError, match="(?i)joint coverage"):
        simion.flight_request(Inputs(), carrier_pa=arrays["inner"], **args)
    op = simion.flight_request(Inputs(), coverage=coverage, accuracy=accuracy, arrays=arrays, **args)
    work = tmp_path/"work"
    work.mkdir()
    op.prepare(work)
    sizes = {part.name: part.peak for part in op.growth}
    assert sizes["Working copies"] == sum((work/p).stat().st_size for p in op.collect(work).copies)
    assert sizes["IOB template"] == (work/"structure.iob").stat().st_size == seed.stat().st_size
    assert (work/"window2.pa0").read_bytes() == arrays["outer"].read_bytes()
    assert (work/"window2.pa-surf").read_bytes() == b"surf"
    header = (work/"config.lua").read_text().splitlines()[1]
    controls = (work/"run.lua").read_text()
    assert controls.index("field inner") < controls.index("field outer")
    assert controls.count("Q/1") == controls.count("Q/2") == 1
    evidence = json.loads(header.removeprefix("-- msdesign terminal "))
    assert evidence["problem"] == problem and [w["source"] for w in evidence["windows"]] == ["inner","outer"]
    # Field selection starts with the inner window. Collision coverage still spans the full domain.
    def mask(name, extent, step, cropped):
        labels = tmp_path/(name+".pa#")
        dims = np.rint(np.subtract(extent.high_m, extent.low_m)/step).astype(int)+1
        labels.write_bytes(struct.pack("<iidiiiiddd", -2, 1, 1e5, *dims, 1 << 28, *([step*1000]*3))
                           + np.full(dims, 200001., dtype="<f8").tobytes())
        labels.with_suffix(".json").write_text(json.dumps(dict(
            problem=problem, owners=meta["owners"], local=cropped, shape=dims.tolist(),
            origin_m=extent.low_m, pitch_m=[step]*3)))
        return labels

    whole = mask("complete", domain, .0005, False)
    detail = mask("detail", box, .00025, True)
    def masked(region):
        return simion.flight_request(Inputs(), coverage=coverage, accuracy=accuracy, arrays=arrays,
                                     collision_pas=((detail, region), whole), **args)

    with pytest.raises(ValueError, match="(?i)cropped edge"):
        masked(box)
    with pytest.raises(ValueError, match="4 numbered"):
        masked(inner)
    args["seed_iob"] = template(4)
    request = masked(inner)
    assert request.key != op.key and request.key != masked(trusted).key
    separate = tmp_path/"separate"
    separate.mkdir()
    request.prepare(separate)
    assert {"collision1.pa", "collision2.pa"} <= set(request.collect(separate).copies)
    lua = (separate/"run.lua").read_text()
    assert "_collision_pa_first = 3" in lua and "field:field_vc" in lua
    config = json.loads((separate/"config.lua").read_text().splitlines()[1].removeprefix("-- msdesign terminal "))
    assert [r["pitch_mm"][0] for r in config["collision"]] == [.25, .5]
    path = detail.with_suffix(".json")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), problem="another geometry")))
    with pytest.raises(ValueError, match="(?i)source"):
        masked(inner)
    arrays["outer"].with_suffix(".pa3").write_bytes(b"extra")
    with pytest.raises(ValueError, match="(?i)changed"):
        op.check_inputs()
    path = arrays["inner"].with_suffix(".json")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), parent=str(tmp_path/"other.pa0"))))
    with pytest.raises(ValueError, match="(?i)parent response"):
        native_windows(coverage, arrays, accuracy)
    arrays["outer"].with_suffix(".pa-surf").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="(?i)fractional"):
        native_windows(coverage, arrays, accuracy)


def test_nested_windows_keep_each_scale_and_inherit_only_trusted_faces(tmp_path):
    from msdesign.adapters.simion.windows import TRANSFER, native_windows, plan_windows
    from msdesign.fields.accuracy import FieldAccuracy, Refinement, Resolution
    from msdesign.geometry.extent import Extent

    def cube(mm):
        return Extent((-mm*.001,)*3, (mm*.001,)*3)

    local = {"fine": (cube(1.625), cube(1.25), cube(1.)),
             "mid": (cube(2.), cube(1.75), cube(1.5))}
    targets = (Refinement(("line", k), local[k][2], Resolution.isotropic(h))
               for k, h in (("mid", .000125), ("fine", .0000625)))
    accuracy = FieldAccuracy(Resolution.isotropic(.00025), tuple(targets))

    def plan():
        return plan_windows("one", cube(3.), accuracy, whole="outer", local=local)

    coverage = plan()
    assert [w.spacing_m[0] for w in coverage.windows] == [.0000625, .000125, .00025]
    arrays = {w.source: tmp_path/(w.source+".pa0") for w in coverage.windows}
    for w in coverage.windows:
        path = arrays[w.source]
        shape = np.rint(np.subtract(w.computed.high_m, w.computed.low_m)/w.spacing_m).astype(int)+1
        meta = dict(origin_m=w.computed.low_m, problem=w.problem, shape=shape.tolist(), pitch_m=w.spacing_m,
                    groups=[["a","x"]], owners=[[1,"a","rod","electrode",[0.]*3,[.001]*3]])
        if w.source in local:
            meta.update(parent=str(arrays["mid" if w.source == "fine" else "outer"]), transfer=TRANSFER)
        path.with_suffix(".json").write_text(json.dumps(meta))
        path.write_bytes(struct.pack("<iidiiiiddd", -2, 1, 1e5, *shape, 1600, *np.multiply(w.spacing_m, 1e3)))
    assert len(native_windows(coverage, arrays, accuracy)) == 3
    local["mid"] = cube(2.), cube(1.55), cube(1.5)
    with pytest.raises(ValueError, match="(?i)trusted"):
        native_windows(plan(), arrays, accuracy)
    path = arrays["mid"].with_suffix(".json")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), transfer="unknown")))
    with pytest.raises(ValueError, match="(?i)node transfer"):
        native_windows(coverage, arrays, accuracy)


def test_fast_adjust_is_saved_before_launch_with_independent_native_files(tmp_path):
    settings = flight_settings(tmp_path)
    pa = settings["carrier_pa"]
    work = tmp_path/"work"
    work.mkdir()
    with pytest.raises(ValueError, match="(?i)group"):
        _flight_request(**dict(settings, voltages_v={("A","g"): 40.}))
    inputs = Inputs()
    op = simion.flight_request(inputs, executable=sys.executable, namespace="test", **settings)
    with pytest.raises(ValueError, match="transparent"):
        simion.flight_request(inputs, executable=sys.executable, namespace="test", interface_step_s=1e-10, **settings)
    settings["voltages_v"]["A","g"] = 99.
    assert op.prepare(work)[0] == sys.executable
    artifacts = op.collect(work)
    labels = pa.with_suffix(".pa#")
    assert dict(op.inputs)[str(labels)][2] == labels.stat().st_size
    assert set(artifacts.copies) == {"carrier.pa0", "carrier.pa1", "carrier.pa2", "carrier.pa-surf"}
    family, = (files for key, _, files in artifacts.outputs if key == "working")
    assert set(family) == {*artifacts.copies, "run.iob", "config.lua"}
    assert dict((k, files) for k, _, files in artifacts.outputs)["motion"] == (
        "config.lua", "run.fly2", "fly_started", "fly_completed", "terminal.json", "trajectory.jsonl")
    settings["voltages_v"]["A","g"] = 40.
    assert '["voltages"]={[1]=40,[2]=0}' in (work/"config.lua").read_text()
    launch = (work/"launch.lua").read_text()
    assert launch.index("MSDESIGN_LOADING_SEED") < launch.index("simion.command(")
    assert launch.index("MSDESIGN_LOADING_PA") < launch.index(":load(domain.pa)") < launch.index("MSDESIGN_WORKBENCH_DOMAIN")
    assert launch.index(":fast_adjust(") < launch.index(":save(domain.pa)") < launch.index("wb:save(")
    program = (work/"run.lua").read_text()
    assert "fast_adjust" not in program
    assert "Fast Adjust 1  A/g" in program and "Fast Adjust 2  B/g" in program
    (work/"run.iob").write_bytes(b"fixture")
    (work/"fly_completed").write_bytes(b"completed\n")
    target = tmp_path/"desktop"
    bindings = simion.workbench_bindings(work)
    assert set(simion.workbench_inputs(work)) == set(bindings.values())
    assert set(bindings) == {
        "config.lua", "run.iob", "run.lua", "run.fly2", "fly_completed", *artifacts.copies}
    assert simion.export_workbench(work, target) == target/"run.iob"
    detached = tmp_path/"detached"
    roles = {**bindings, "events.parquet": tmp_path/"unused"}
    assert simion.export_workbench(roles, detached).read_bytes() == b"fixture"
    assert not (detached/"events.parquet").exists()
    with pytest.raises(ValueError, match="generation"):
        simion.export_workbench({**bindings, "carrier.pa0": detached/"carrier.pa0"}, tmp_path/"mixed")
    with pytest.raises(ValueError, match="family"):
        simion.export_workbench({**bindings, "carrier.pa99": work/"run.iob"}, tmp_path/"extra")
    assert not (target/"launch.lua").exists() and not (target/"process.log").exists()
    assert tmp_path.as_posix() not in (target/"config.lua").read_text()
    with pytest.raises(FileExistsError):
        simion.export_workbench(work, target)
    (work/"carrier.pa3").write_bytes(b"unbound")
    with pytest.raises(ValueError, match="(?i)family"):
        simion.export_workbench(work, tmp_path/"wrong")
    (work/"carrier.pa3").unlink()
    for ext in (".pa0", ".pa1", ".pa2", ".pa-surf"):
        copy = work/("carrier"+ext)
        assert not copy.samefile(pa.with_suffix(ext))
        assert not copy.samefile(target/copy.name)
        assert copy.read_bytes() == (target/copy.name).read_bytes()
    key = _flight_request(**settings).key
    settings["voltages_v"]["A","g"] = 80.
    assert _flight_request(**settings).key != key
    stored = simion.native_inputs(settings["seed_iob"], pa, identify=fingerprint)
    pa.with_suffix(".pa2").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="(?i)changed"):
        simion.flight_request(inputs, executable=sys.executable, namespace="test",
                              dependencies=stored, **settings)
    with pytest.raises(ValueError, match="(?i)changed"):
        op.check_inputs()
    pa.with_suffix(".pa2").unlink()
    with pytest.raises(ValueError, match="(?i)electrode"):
        _flight_request(**settings)


@pytest.mark.parametrize("ext", [".json", ".iob", ".pa3", ".pa-surf", ".pa#"])
def test_sweep_rejects_changed_mapping_seed_or_file_set(tmp_path, ext):
    settings = flight_settings(tmp_path)
    identified = []
    def identify(path):
        identified.append(path)
        return fingerprint(path)

    inputs = SimpleNamespace(identify=identify)
    seed, pa = settings.pop("seed_iob"), settings.pop("carrier_pa")
    fixed = simion.sweep_inputs(inputs, seed, pa, executable=sys.executable,
                                executable_identity=fingerprint(sys.executable))
    def request():
        return simion.flight_request(inputs, namespace="test", **fixed, **settings)
    op = request()
    assert request().key == op.key
    assert len(identified) == len(set(identified))
    assert {"flight.lua", "launch.lua", "voltage_helpers.lua"} <= {p.name for p in identified}
    path = pa.with_suffix(ext)
    if ext == ".json":
        path.write_text(json.dumps({"groups": [["B","g"],["A","g"]], "owners": []}))
    elif ext == ".pa-surf":
        path.unlink()
    else:
        path.write_bytes(b"new")
    for action in (op.check_inputs, lambda: op.prepare(tmp_path), request):
        with pytest.raises(ValueError, match="(?i)changed"):
            action()


def test_flight_inputs_follow_all_bytes(tmp_path):
    root = tmp_path
    settings = dict(seed_iob=root/"one.iob",carrier_pa=root/"world.pa",
                    source=source(), regional=True, duration_s=2e-6, max_step_s=1e-9)
    paths = [root/name for name in ("one.iob","world.pa","world.pa-surf",
                                   "region.pa0","region.pa1","region.pa2","mask.pa")]
    for path in paths:
        path.write_bytes(b"old")
    settings.update(regions=[dict(path=paths[3],volts=[1.,2.],boundary=paths[-1])])
    def key():
        return _flight_request(**settings).key
    for missing in ("volts", "boundary"):
        region = settings["regions"][0]
        saved = region.pop(missing)
        with pytest.raises(ValueError, match="(?i)response voltages"):
            key()
        region[missing] = saved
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


def test_workbench_exit_can_coincide_with_a_live_pa_instance(tmp_path):
    write_raw(tmp_path, [
        ("birth", 1, 0, 1, 1), ("step", 1, 1.0000001, 2, 1, -3), ("terminal", 1, 1, 2, 1, -3),
        ("birth", 2, 0, 0, 0), ("step", 2, 2, 0, 0), ("duration", 2, 2, 0, 0),
    ])
    config = dict(origin_m=[0]*3, duration_s=2e-6, scale=1, guard=True)
    data = dict(shape=[3]*3, pitch_mm=[1]*3, workbench_mm=[[-1]*3,[2]*3],
                ends=[[1,1,1,None],[2,2,1,None]])
    (tmp_path/"config.lua").write_text(birth_binding(source())+"\n-- msdesign terminal "+json.dumps(config))
    (tmp_path/"terminal.json").write_text(json.dumps(data))
    end = simion.read_flight(tmp_path, source(), ()).end_for(17)
    assert end.status == "stopped" and end.reason == "domain_exit"
    assert end.boundary.target == ("workbench","x+") and end.boundary.time_s == end.stop_s == 3e-6


@pytest.mark.parametrize("mode", [-1, -2])
def test_grid_identity_departure_and_ambiguous_contact(tmp_path, mode):
    from msdesign.adapters.desktop import file_stamp
    from msdesign.tracing.terminal import Attribution, ParticleStatus

    write_raw(tmp_path, [
        ("birth", 1, 0, 1, 1), ("step", 1, 2, 2, 1),
        ("step", 1, 2.001, 2, 1, -1), ("terminal", 1, 2, 2, 1, -1),
        ("birth", 2, 0, 0, 0), ("step", 2, 2, -2, -1), ("duration", 2, 2, -2, -1),
    ])
    raw = tmp_path / "trajectory.jsonl"
    rows = list(map(json.loads, raw.read_text().splitlines()))
    for r in rows[-2:]:
        r[9] = 0
    raw.write_text("\n".join(map(json.dumps, rows)))
    labels = tmp_path / "field.pa#"
    nodes = np.zeros((3, 3, 10), dtype="<f8")
    nodes[1, 1, 3] = 201.
    header = struct.pack("<iidiiii", mode, 1, 100., 10, 3, 3, 0)
    labels.write_bytes(header + (struct.pack("<ddd", 1., 1., 1.) if mode == -2 else b"") + nodes.tobytes())
    config = dict(origin_m=[-.001]*3, duration_s=2e-6, scale=1, guard=True, native_births=True,
                  labels=str(labels), stamp=file_stamp(labels), owners=[
                      [1, "A", "rod", "electrode", [.003,0,0], [.004,.002,.002]],
                      [1, "B", "rod", "electrode", [.007,0,0], [.008,.002,.002]]])
    data = dict(shape=[10,3,3], pitch_mm=[1]*3, ends=[[2,2,0,None,3,100,1],[1,2,1,None,2,100,1]])

    def read():
        (tmp_path/"config.lua").write_text(birth_binding(source())+"\n-- msdesign terminal "+json.dumps(config))
        (tmp_path/"terminal.json").write_text(json.dumps(data))
        return simion.read_flight(tmp_path, source(), ())

    obs = read()
    assert obs.end_for(17).boundary.target == ("A","rod")
    assert simion.contact_inputs(tmp_path, source())[-1] == labels
    with pytest.raises(ValueError, match="numbered"):
        config["stamp"][2] += 1
        read()
    with pytest.raises(ValueError, match="numbered"):
        simion.contact_inputs(tmp_path, source())
    config["stamp"] = file_stamp(labels)
    data["mirror"] = [True, False, False]
    with pytest.raises(ValueError, match="mirror"):
        read()
    from msdesign.adapters.simion.terminal import _ContactGrid
    half = _ContactGrid(dict(config, mirror_x=True), data)
    with pytest.raises(ValueError, match="Numbered"):
        half.touching(np.array([-.004, 0., 0.]))
    mirrored = tmp_path / "half.pa#"
    mirrored.write_bytes(struct.pack("<iidiiii", mode, 1, 100., 10, 3, 3, 1) + labels.read_bytes()[32:])
    from msdesign.adapters.simion.requests import _fit_pa
    domain = dict(pa=mirrored, origin=[-1.]*3, scale=1., mirror_x=True)
    box = dict(xl=np.nextafter(-10., 0.), xr=8., yl=-1., yr=1., zl=-1., zr=1.)
    _fit_pa(box, domain)
    assert box["xl"] == -10.
    with pytest.raises(ValueError, match="Workbench x"):
        _fit_pa(dict(box, xl=-9.9), domain)
    half = _ContactGrid(dict(config, labels=str(mirrored), stamp=file_stamp(mirrored), mirror_x=True), data)
    assert half.contact(1., np.array([-.004, 0., 0.])).target == ("A","rod")
    del data["mirror"]
    obs = read()
    role, layer = simion.occupied_nodes(tmp_path, source(), slot=1, axis=2, index=1)
    assert role == "both" and not layer.flags.writeable
    np.testing.assert_array_equal(layer, [[.002, 0., 0.]])
    config["owners"][0][3] = "transparent"
    assert read().end_for(17).boundary.basis is Attribution.UNKNOWN
    assert not simion.occupied_nodes(tmp_path, source(), slot=1, axis=2, index=1)[1].size
    config["owners"][0][3] = "electrode"
    read()
    with pytest.raises(ValueError, match="(?i)slot"):
        simion.occupied_nodes(tmp_path, source(), slot=0, axis=2, index=1)
    config["collision"] = [dict(config, shape=data["shape"], pitch_mm=data["pitch_mm"],
                                active_mm=[-1,-1,-1,8,1,1])]
    with pytest.raises(ValueError, match="(?i)Contact PA"):
        read()  # a field callback may not silently supply the contact slot
    del config["collision"]
    outside = obs.end_for(83)
    assert outside.status is ParticleStatus.ACTIVE and outside.reason is StopReason.DURATION
    assert outside.boundary.target == ("pa","x-") and outside.boundary.time_s == pytest.approx(4e-6)
    assert obs.with_absorbing_electrodes([("A","rod")]).end_for(17).loss == "absorbed"
    assert obs.end_for(17).loss is None
    with pytest.raises(ValueError):
        transmission(source(), obs)
    config["owners"][1][4:] = config["owners"][0][4:]
    ambiguous = read().with_absorbing_electrodes([("A","rod")]).end_for(17)
    assert ambiguous.boundary.basis is Attribution.AMBIGUOUS
    assert ambiguous.boundary.target is ambiguous.loss is None
    # A successful Fly can still have a missing, reused or unexpected secondary slot.
    original = data["ends"]
    for rows in (original[:1], [original[0]]*2, [*original, [3,2,1,None,2,100,1]]):
        data["ends"] = rows
        with pytest.raises(ValueError, match="(?i)slot"):
            read()
    data["ends"] = original
    data["ends"][0][4] = 4
    with pytest.raises(ValueError, match="(?i)birth clock"):
        read()
    data["ends"][0][4] = 3
    labels.write_bytes(b"changed")
    with pytest.raises(ValueError, match="(?i)array"):
        read()

def test_native_callbacks_report_one_start_and_require_ordered_completion(tmp_path):
    from msdesign.adapters.simion.evidence import observe
    from msdesign.invocations.operation import Evidence

    log = tmp_path/"process.log"
    log.write_bytes(b"lua: IOB file loading failed: bad program\n")
    assert observe(tmp_path, 1, action="fly") == Evidence(False, "fly", 0)
    assert observe(tmp_path, 0, action="fly") == Evidence(False, "fly", None)
    log.write_bytes(b"MSDESIGN_LOADING_SEED\nMSDESIGN_SEED_REJECTED\n")
    assert observe(tmp_path, 1, action="fly") == Evidence(False, "fly", 0)
    log.write_bytes(log.read_bytes() + b"MSDESIGN_FLY_REQUESTED\n")
    assert observe(tmp_path, 1, action="fly") == Evidence(False, "fly", None)
    log.write_bytes(b"MSDESIGN_REFINE_STARTED file\n")
    assert not observe(tmp_path, 0, action="refine").complete
    log.write_bytes(log.read_bytes() + b"MSDESIGN_FIELD_COMPLETED\n")
    assert observe(tmp_path, 0, action="refine").complete
    (tmp_path/"fly_started").write_bytes(b"started\n")
    assert observe(tmp_path, 0, action="refine") == Evidence(False, "fly", 1)
    (tmp_path/"fly_completed").write_bytes(b"completed\n")
    lines = [b"MSDESIGN_FLY_REQUESTED", b"MSDESIGN_FLY_STARTED",
             b"MSDESIGN_FLY_COMPLETED", b"MSDESIGN_COMMAND_COMPLETED"]
    log.write_bytes(b"\n".join(reversed(lines)))
    assert observe(tmp_path, 0, action="fly") == Evidence(False, "fly", 1)
    log.write_bytes(b"\n".join(lines))
    assert observe(tmp_path, 0, action="fly") == Evidence(True, "fly", 1)
    log.write_bytes(b"error,Failure in running Lua segment.\n"+log.read_bytes())
    assert observe(tmp_path, 0, action="fly") == Evidence(False, "fly", 1)


def test_transparent_plates_keep_adjustable_interfaces_on_export(tmp_path):
    from msdesign.adapters.simion.geometry import plate_gem
    from msdesign.fields.drive import PulseDrive, StaticDrive
    from msdesign.fields.wiring import DriveTable
    from msdesign.adapters.simion.grid import owners

    x, y, z = ("A", "x"), ("A", "y"), ("B", "shield")
    args = dict(pitch_m=(.0005, .0005, .00025), width_m=.004, backing_m=.001, groups=(y,z,x))
    via, _ = plate_gem(gap_m=(.005,.01), transparent_internal=True, **args)
    assert [row[3] for row in owners(via)] == ["electrode", "transparent", "electrode"]
    assert "box3d(0,0,15,4,4,16)" in via
    settings = flight_settings(tmp_path)
    pa = settings["carrier_pa"]
    pa.with_suffix(".pa3").write_bytes(b"fixture")
    pa.with_suffix(".json").write_text(json.dumps(dict(groups=[y,z,x], owners=owners(via))))
    settings.pop("voltages_v")
    settings.update(executable=sys.executable, namespace="test", drive_record=True, drives=DriveTable({
        y: StaticDrive(40.), z: PulseDrive(25., 3e-6, 4e-6), x: StaticDrive(0.)}))
    request = simion.flight_request(Inputs(), interface_step_s=1e-10, **settings)
    assert request.key != simion.flight_request(Inputs(), interface_step_s=2e-10, **settings).key
    with pytest.raises(ValueError, match="Interface step"):
        simion.flight_request(Inputs(), interface_step_s=1e-7, **settings)
    work = tmp_path/"through"
    work.mkdir()
    request.prepare(work)
    assert '["through_mm"]={[2]=5}' in (work/"config.lua").read_text()
    assert "adjustable _interface_step_us = 0.0001" in (work/"run.lua").read_text()
    (work/"run.iob").write_bytes(b"fixture")
    (work/"fly_completed").write_bytes(b"completed\n")
    header = struct.pack("<iidiiiiddd", -2, 1, 1e5, 9, 9, 65, 1600, .5, .5, .25)
    nodes = np.zeros((65, 9, 9), dtype="<f8")
    nodes[[0, 20]] = nodes[60:] = 2e5
    nodes[20, 1:-1, 1:-1] = 0.
    for i in range(4):
        (work/f"carrier.pa{i}").write_bytes(header + nodes.tobytes())
    simion.export_workbench(work, tmp_path/"verified")
    for i, index, value in ((3, (20, 1, 2), 2e5), (0, (20, 8, 2), 0.)):
        part = work/f"carrier.pa{i}"
        damaged = nodes.copy()
        damaged[index] = value
        part.write_bytes(header + damaged.tobytes())
        with pytest.raises(ValueError, match="interface"):
            simion.export_workbench(work, tmp_path/"invalid")
        assert not (tmp_path/"invalid").exists()
        part.write_bytes(header + nodes.tobytes())
    config = work/"config.lua"
    config.write_text(config.read_text().replace('"transparent"', '"electrode"'))
    with pytest.raises(ValueError, match="ownership"):
        simion.export_workbench(work, tmp_path/"unbound")
    assert not (tmp_path/"unbound").exists()

    for width in (.0005, .0039):
        with pytest.raises(ValueError, match="aligned"):
            plate_gem(gap_m=.005, transparent_internal=True, **{**args, "width_m": width})
    for gaps in ((.0051,.01), (.005,), (.005,0.), (1e-16,.01)):
        with pytest.raises(ValueError):
            plate_gem(gap_m=gaps, transparent_internal=True, **args)


def test_offline_voltage_translation_keeps_steady_groups_in_the_pa():
    from msdesign.adapters.simion.geometry import plate_gem
    from msdesign.adapters.simion.grid import owners
    from msdesign.adapters.simion.voltages import _clock_s, scalable_inputs, voltage_settings
    from msdesign.fields.drive import PulseDrive, Ramp, StaticDrive, Sweep
    from msdesign.fields.wiring import Connection, DriveTable, Wiring

    mode, gate = ("A", "mode"), ("B", "gate")
    x, y, z = ("A", "x"), ("A", "y"), ("B", "shield")
    gem, groups = plate_gem(pitch_m=.00025, width_m=.004, gap_m=.01, backing_m=.001, groups=(y,z,x))
    assert groups == {z: 2, y: 1, x: 3}
    assert all(row[3] == "electrode" for row in owners(gem))
    assert "box3d(0,0,10,4,4,10)" in gem and "box3d(0,0,20,4,4,21)" in gem
    table = DriveTable({mode: RFDrive(70., 1e6, stop_s=2e-6), gate: PulseDrive(3., 1e-6, 2e-6)},
                       Wiring({x: Connection(4, {gate: 1, mode: 1}), y: Connection(4, {mode: -1}),
                               z: Connection(-5, {})}))
    plan = voltage_settings(table, groups, display_s=.25e-6)
    with pytest.raises(ValueError, match="static"):
        scalable_inputs(table, groups)
    fixed = DriveTable({mode: StaticDrive(1.5)}, Wiring({
        y: Connection(5., {mode: 2.}), x: Connection(-1.5, {mode: -1.})}))
    rows, panel = scalable_inputs(fixed, (y, x))
    assert rows == [[list(mode), [2., -1.]], [None, [5., -1.5]]] and panel == {1: 1.5, 2: 1.}
    assert fixed.voltages_v(0.) == {y: 8., x: -3.}
    assert plan.fast_adjust_v == pytest.approx({1: -66., 2: -5., 3: 74.})
    assert table.describe(y) == "A/y <- 4.0 V -1.0*A/mode"
    assert plan.program.index("adj_elect01 =") < plan.program.index("adj_elect03 =")
    with pytest.raises(TypeError):
        plan.fast_adjust_v[1] = -70.
    assert plan.breaks_us == (1., 2.)
    assert "adj_elect02" not in plan.program and "adj_elect03" in plan.program and "adj_elect01" in plan.program
    assert "local ms_t = ion_time_of_flight*1e-6" in plan.program
    assert "adjustable _ms_b" not in plan.program
    assert "adj_elect03 = (4.0+" in plan.program
    assert plan.inputs[mode].endswith("_A_mode")
    assert all(line.startswith("adjustable _") for line in plan.program.splitlines() if line.startswith("adjustable "))
    assert "return {_ms_switch1_us,_ms_switch2_us}" in plan.program
    assert f"adjustable {plan.inputs[mode]}_peak_v = 70" in plan.program
    edge = 0.2e-6
    us = edge*1e6
    assert _clock_s(us, [us], [edge]) == edge
    assert _clock_s(np.nextafter(us, 0), [us], [edge]) < edge
    stamp = .02800000000000001
    assert _clock_s(stamp, [], []) == stamp*1e-6
    birth = 2.71e-6
    assert _clock_s(2.85, [], [], birth) == birth+(2.85-birth*1e6)*1e-6
    from msdesign.adapters.simion.trajectories import _track_clock_s
    switch = 2.85e-6
    node = switch*1e6
    native = np.array([birth*1e6, np.nextafter(node, 0), node, node, 2.9])
    ticks = _track_clock_s(native-birth*1e6, birth, [switch])
    assert ticks[1] < ticks[2] == ticks[3] == switch
    np.testing.assert_array_equal(ticks, [_clock_s(t, [node], [switch], birth) for t in native])
    assert "ion_time_of_flight<_ms_switch2_us" in plan.program and "math.sin" in plan.program
    with pytest.raises(ValueError):
        voltage_settings(table, {y: 1, x: 2}, display_s=0.)
    continuous = voltage_settings(DriveTable({z: RFDrive(70., 1e6)}), {z: 1}, display_s=0.)
    assert continuous.program and not continuous.breaks_s
    swept = RFDrive(Ramp(1e-6, 2e-6, 1, 2, "linear"), Sweep(1e-6, 2e-6, 1e6, 2e6))
    program = voltage_settings(table.updated({mode: swept}), groups, display_s=0.).program
    assert program.count("adjustable _ms_switch") == 2
    assert "_ms_switch1_us/1e6" in program and "_ms_switch2_us/1e6" in program
    assert "return {_ms_switch1_us,_ms_switch2_us}" in program
    dc = DriveTable({z: StaticDrive(0)})
    assert voltage_settings(dc, {z: 1}, display_s=0.).program == ""


def test_unmirrored_hexapole_node_derivative(tmp_path):
    from msdesign.adapters.simion.inputs import potential_nodes
    from msdesign.analysis.sensitivity import central_slopes

    pa = tmp_path/"potential.pa0"
    x = np.arange(-2, 3)*.125
    nodes = np.broadcast_to(x**3, (3, 3, 5))
    pa.write_bytes(struct.pack("<iidiiiiddd", -2, 1, 1e5, 5, 3, 3, 1600, .125, .125, .125)
                   + nodes.astype("<f8").tobytes())
    indices = (1, 1, np.arange(5))
    with pytest.raises(ValueError, match="mirror"):
        potential_nodes(pa, indices, mirror_x=True)
    v, pitch = potential_nodes(pa, indices, mirror_x=False)
    slopes = central_slopes(steps=[2*pitch[0]], minus=[[v[0]]], plus=[[v[-1]]],
                            half_minus=[[v[1]]], half_plus=[[v[3]]])
    assert -slopes.fine[0, 0] == pytest.approx(-15.625)
    assert (4*slopes.fine-slopes.coarse)[0, 0] == pytest.approx(0.)
