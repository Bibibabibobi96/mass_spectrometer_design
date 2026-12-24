from dataclasses import replace
from math import sqrt
import subprocess
import sys

import numpy as np
import pytest

from msdesign import particles, physics, tracing
from msdesign.analysis.beam.comparison import paired_arrivals
from msdesign.analysis.beam.passage import arrival_outcomes, arrival_totals, final_transmission, transmission
from msdesign.analysis.beam.population import event_totals
from msdesign.analysis.curves import gaussian_fwhm, half_height, histogram, square_law_resolution
from msdesign.analysis.motion.history import event_sequence
from msdesign.analysis.statistics import moments, tally, weighted_quantiles
from msdesign.fields.electric import AxialField
from msdesign.geometry.shapes import ObservationPlane
from msdesign.physics.quantities import integers64
from msdesign.store.codecs.observations import read_observations, write_observations
from msdesign.tracing.observations import Observation
from msdesign.tracing.terminal import Loss, StopReason, TrackEnd

E = 1.602176634e-19
U = 1.66053906660e-27
ME = 9.1093837015e-31


def source(species, z=0.0, birth=0.0, vz=0.0):
    return particles.ParticleRelease(species=species, particle_id=[17], weight=[1.0],
                                      time_s=[birth], position_m=[[0, 0, z]],
                                      velocity_m_s=[[0, 0, vz]])


def test_physical_inputs_are_promoted_before_arithmetic_and_ids_stay_exact():
    species = physics.ion(np.float32(100), np.int32(-1))
    assert species == physics.ion(100, -1)
    assert type(species.charge_to_mass_c_kg) is float

    class DesignSpecies(physics.Species):
        @property
        def charge_to_mass_c_kg(self):
            return 0.  # Same stored mass and charge, different dynamics.

    with pytest.raises(TypeError, match="Species"):
        source(DesignSpecies(species.kind, species.mass_kg, species.charge_c))
    for bad in (True, np.bool_(True), "100", 100j, np.nan, np.inf):
        with pytest.raises(ValueError):
            physics.ion(bad, 1)
    for bad in (True, 1., 0):
        with pytest.raises(ValueError):
            physics.ion(100, bad)
    high = 2**53 + 1
    assert integers64([np.uint64(high), 2]).tolist() == [high, 2]
    for bad in ([True, 2], [1., 2], np.array([2**63], dtype=np.uint64), [2**63]):
        with pytest.raises(ValueError):
            integers64(bad)
    positions = np.zeros((1, 3), dtype=np.float64)
    baseline = replace(source(species), position_m=positions)
    positions[0, 2] = .002
    changed = replace(baseline, position_m=positions)
    assert baseline.position_m[0, 2] == 0 and changed.position_m[0, 2] == .002
    for name in ("particle_id", "time_s", "weight", "velocity_m_s"):
        column = getattr(baseline, name)
        assert np.shares_memory(column, getattr(changed, name))
        with pytest.raises(ValueError):
            column.setflags(write=True)
    with pytest.raises(ValueError):
        replace(baseline, position_m=[[0, True, 0]])
    with pytest.raises(ValueError):
        replace(baseline, weight=np.array([1+0j]))


@pytest.mark.parametrize("scale,birth", [(1.0, 0.0), (0.5, 0.0), (0.6, 0.0), (1.0, 3e-6)])
def test_two_zone(scale, birth):
    release = source(physics.ion(100, 1), z=scale * 0.001, birth=birth)
    field = AxialField.from_potentials(scale*np.array([0., .004, .010, .012]), (100, 50, 0, 0))
    plane = ObservationPlane.axial("out", field.edges_m[-1])
    trace = tracing.trace_axial_reference(release, field, planes=(plane,), duration_s=5e-6)
    obs = trace.observation.select(plane=plane, direction=1)
    first_speed = sqrt(2 * E * 37.5 / (100 * U))
    exit_speed = sqrt(2 * E * 87.5 / (100 * U))
    expected = scale * (2 * 0.003 / first_speed + 2 * 0.006 / (first_speed + exit_speed)
                        + 0.002 / exit_speed)
    assert abs(obs.tof_s()[0] - expected) < 2e-10
    assert abs(obs.time_s[0] - (birth + expected)) < 2e-10
    assert abs(obs.velocity_m_s[0, 2] - exit_speed) < 2e-4
    assert obs.particle_id.tolist() == [17]
    assert transmission(release, obs) == 1


@pytest.mark.parametrize("species,mass,sign", [(physics.ion(100, 1), 100 * U, 1),
                                               (physics.ion(100, -1), 100 * U, -1),
                                               (physics.electron(), ME, -1)])
def test_signed_uniform(species, mass, sign):
    from msdesign.tracing.snapshots import SampleStatus, Snapshots

    release = source(species)
    plane = ObservationPlane.axial("probe", sign * 0.0001)
    obs = tracing.trace_axial_reference(release, AxialField([-.001, .001], [100.]),
                                        planes=(plane,), duration_s=5e-6).observation
    expected_tof = sqrt(2 * 0.0001 * mass / (100.0 * E))
    assert obs.particle_id.tolist() == [17]
    assert obs.direction.tolist() == [sign]
    assert obs.time_s[0] == pytest.approx(expected_tof, rel=1e-6)
    assert obs.velocity_m_s[0, 2] == pytest.approx(sign * 100.0 * E * expected_tof / mass, rel=1e-6)
    ideal = tracing.trace_axial(release, AxialField([-.001, .001], [100.]), duration_s=expected_tof)
    times = [-1., 0., expected_tof/2, expected_tof, np.nextafter(expected_tof, np.inf)]
    frames = Snapshots.from_motion(ideal, times, velocity_side="after")
    assert frames.status[:, 0].tolist() == [SampleStatus.NOT_BORN, *[SampleStatus.PRESENT]*3,
                                          SampleStatus.NOT_COMPUTED]
    assert frames.position_m[2, 0, 2] == pytest.approx(sign*.0001/4, rel=1e-8)
    assert frames.velocity_m_s[2, 0, 2] == pytest.approx(sign*100*E*expected_tof/(2*mass), rel=1e-8)
    assert frames.unresolved[:, 0].tolist() == [False]*4 + [True]
    with pytest.raises(ValueError, match="(?i)analytical segment"):
        Snapshots.from_motion(ideal, times, max_gap_s=1.)


def test_birth_on_plane_and_boundary_crossing():
    field = AxialField([0, 0.004, 0.01], [0, 0])
    release = source(physics.ion(100, 1), z=0.004, vz=1000)
    plane = ObservationPlane.axial("grid", .004)
    obs = tracing.trace_axial_reference(release, field, planes=(plane,), duration_s=1e-5).observation
    obs = obs.select(plane=plane, direction=1)
    assert transmission(release, obs) == 0
    assert obs.ends[0].reason is StopReason.DOMAIN_EXIT
    release = source(physics.ion(100, 1), vz=1000)
    obs = tracing.trace_axial_reference(release, field, planes=(plane,), duration_s=1e-5).observation
    assert obs.crossing.tolist() == [1]
    assert obs.time_s[0] == pytest.approx(4e-6)


def test_final_transmission_keeps_terminal_order():
    release = particles.ParticleRelease(
        species=physics.ion(100, 1), particle_id=[17, 83], weight=[1, 3], time_s=[0, 0],
        position_m=np.zeros((2, 3)), velocity_m_s=[[0, 0, 1000], [0, 0, 500]],
    )
    plane = ObservationPlane.axial("exit", .001)
    obs = tracing.trace_axial_reference(release, AxialField([0, .002], [0]),
                                        planes=(plane,), duration_s=1.5e-6).observation
    selected = obs.select(plane="exit", direction=1)
    assert transmission(release, selected) == .25
    task = arrival_outcomes(selected)
    assert task.pending_ids.tolist() == [83] and task.totals().bounds == (.25, 1.)
    with pytest.raises(ValueError, match="(?i)unknown"):
        final_transmission(release, selected)
    swapped = replace(release, particle_id=[83, 17], weight=[3, 1],
                      velocity_m_s=release.velocity_m_s[::-1])
    with pytest.raises(ValueError, match="(?i)population"):
        final_transmission(swapped, selected)


def counted_observation():
    release = particles.ParticleRelease(
        species=physics.ion(100, 1), particle_id=[17, 23, 41], weight=[1, 2, 1],
        time_s=[1e-6, 2e-6, 3e-6], position_m=np.zeros((3, 3)), velocity_m_s=np.zeros((3, 3)),
    )
    plane = ObservationPlane.axial("exit", 0.01, instance="fixture", radius_m=0.001)
    obs = Observation((plane,), (-1, 1), [23, 17, 17], [5e-6, 6e-6, 7e-6],
                      [[0, 0, 0.01]] * 3, [[0, 0, -2], [0, 0, 2], [0, 0, 3]],
                      [0] * 3, [-1, 1, 1], [1, 1, 2],
                      [TrackEnd(17, StopReason.PLANE, complete=True),
                       TrackEnd(23, StopReason.DOMAIN_EXIT, complete=True),
                       TrackEnd(41, StopReason.CONTACT, complete=True, loss=Loss.ABSORBED)],
                      method="fixture", source=release)
    return release, obs


def test_batch_rows_preserve_exact_ids_and_original_denominator():
    release, _ = counted_observation()
    low, high = -(2**63), 2**63 - 1
    release = replace(release, cohort="beam", particle_id=[high, low, 0])
    part = release.batch([0, high])
    assert part.particle_id.tolist() == [0, high] and part.cohort == "beam"
    assert part.time_s.tolist() == [3e-6, 1e-6]
    assert release.batch(release.particle_id) is release
    assert release.rows_for([low, low, 0], coverage="events").tolist() == [1, 1, 2]
    assert release.rows_for([0, high, low], coverage="complete").tolist() == [2, 0, 1]
    assert release.batch([]).velocity_m_s.shape == (0, 3)
    for wrong in ([low, low], [1], [True]):
        with pytest.raises(ValueError):
            release.batch(wrong)
    with pytest.raises(ValueError, match="(?i)missing ID"):
        release.rows_for(part.particle_id, coverage="complete")
    with pytest.raises(ValueError, match="(?i)population"):
        release.require_same_births(part)
    assert release.birth_digest == replace(release).birth_digest
    assert release.birth_digest != replace(release, cohort="second").birth_digest
    assert release.birth_digest != release.batch([low, 0, high]).birth_digest


def test_interval_rounding_does_not_change_exact_samples_or_join_real_gaps():
    from msdesign.physics.quantities import gap_exceeded
    from msdesign.tracing.motion import MotionOrigin, SampledTrack
    from msdesign.tracing.snapshots import SampleStatus, Snapshots

    dt = 2e-9
    assert gap_exceeded(0., np.nextafter(dt, np.inf), dt)
    assert gap_exceeded(1e12, np.nextafter(1e12, np.inf), dt)
    for epoch in (0., 1e-4):
        beam = source(physics.ion(100, 1), birth=epoch, vz=1000.)
        t = epoch + np.arange(225)*dt
        assert np.any(np.diff(t) > dt)
        p = np.zeros((len(t), 3))
        p[:, 2] = 1000.*(t-epoch)
        end = TrackEnd(17, StopReason.DURATION, complete=True, stop_s=t[-1])
        track = SampledTrack(t, p, np.broadcast_to([0., 0., 1000.], p.shape), end, origin=MotionOrigin(beam))
        mid = (t[:-1]+t[1:])/2
        assert track.segments(dt) == ((0, len(t)),)
        assert track.state_at(np.nextafter(t[1], t[2])) is None
        frames = Snapshots.from_tracks(beam, [track], mid, max_gap_s=dt)
        assert np.all(frames.status == SampleStatus.PRESENT)
        assert np.array_equal(track.time_s, t)
        shorter = dt-1e-15
        assert track.state_at(mid[0], max_gap_s=shorter) is None
        assert len(track.segments(shorter)) == len(t)
        failed = replace(track, end=TrackEnd(17, StopReason.SOLVER_FAILURE, complete=False))
        frames = Snapshots.from_tracks(beam, [failed], [mid[0], t[-1], t[-1]+dt], max_gap_s=dt)
        assert frames.status[:, 0].tolist() == [SampleStatus.MISSING, SampleStatus.PRESENT, SampleStatus.UNKNOWN]


def test_jump_sides_gap_limit_and_no_interpolation_through_a_reflection(tmp_path, monkeypatch):
    from msdesign.tracing.motion import MotionOrigin, SampledTrack
    from msdesign.tracing.crossings import sampled_crossings
    from msdesign.tracing.terminal import State

    p = np.array([[0.,0.,0.], [0.,0.,2.], [0.,0.,2.], [0.,0.,0.]])
    v = np.array([[0.,0.,2.]]*2 + [[0.,0.,-2.]]*2)
    track = SampledTrack([0.,1.,1.,2.], p, v, TrackEnd(17, StopReason.DURATION, complete=True, stop_s=2.))
    p.fill(99.)
    with pytest.raises(ValueError, match="(?i)before"):
        track.state_at(1.)
    assert track.state_at(1., side="before").velocity_m_s[2] == 2.
    assert track.state_at(1., side="after").velocity_m_s[2] == -2.
    assert track.state_at(.5) is None and track.state_at(.5, max_gap_s=.99) is None
    assert track.state_at(3., max_gap_s=2.) is None
    assert track.state_at(.5, max_gap_s=1.) == State(.5, (0,0,1), (0,0,2))
    assert track.state_at(1.5, max_gap_s=1.) == State(1.5, (0,0,1), (0,0,-2))
    np.testing.assert_equal(track.positions_at([1., .5, -1., 1.5, 3.], max_gap_s=1.)[:, 2],
                            [2., 1., np.nan, 1., np.nan])
    from msdesign.tracing.snapshots import Snapshots
    group = particles.ParticleRelease(physics.ion(100, 1), [17], [1], [0], [[0]*3], [[0, 0, 2]])
    track = replace(track, origin=MotionOrigin(group, "bounce"))
    from msdesign.store.codecs.tracks import read_track_samples, read_tracks, write_tracks
    # Split exactly between the two states at t=1.
    monkeypatch.setattr("msdesign.store.codecs.tracks.MOTION_ROWS", 2)
    path = tmp_path / "jumps.parquet"
    write_tracks(path, group, (track,), frame="lab", basis="reflection")
    track, = read_tracks(path, group, frame="lab", basis="reflection", ends=(track.end,), particle_ids=[17])
    assert track.has_jumps and track.origin.trial == "bounce" and track.origin.source is group
    options = dict(frame="lab", basis="reflection", ends=(track.end,), particle_id=17)
    jump = read_track_samples(path, group, **options, window_s=(1., 1.), quantities="velocity")
    track.origin.require_same(jump.origin)
    assert jump.position_m is None and jump.rows.tolist() == [1, 2]
    np.testing.assert_array_equal(jump.velocity_m_s, track.velocity_m_s[jump.rows])
    empty = read_track_samples(path, group, **options, window_s=(3., 4.), quantities="position")
    assert empty.velocity_m_s is None and empty.position_m.shape == (0, 3)
    for side, expected in (("before", 2.), ("after", -2.)):
        grid = Snapshots.from_tracks(group, [track], [.5, 1., 1.5, 3.], velocity_side=side, max_gap_s=1.)
        np.testing.assert_equal(grid.velocity_m_s[:, 0, 2], [2., expected, -2., np.nan])
        from msdesign.store.codecs.snapshots import read_snapshots, write_snapshots
        path = tmp_path / f"{side}.parquet"
        binding = dict(frame="lab", basis=side)
        write_snapshots(path, grid, **binding)
        loaded = read_snapshots(path, group, quantities="state", ends=grid.ends, **binding)
        track.origin.require_same(loaded.origin)
        assert loaded.velocity_side == side and loaded.at_times([1.]).velocity_m_s[0, 0, 2] == expected
        assert read_snapshots(path, group, quantities="position", ends=grid.ends, **binding).velocity_m_s is None
        with pytest.raises(ValueError, match="(?i)align with positions"):
            replace(grid, velocity_m_s=np.zeros_like(grid.position_m))
    incomplete = replace(track, end=replace(track.end, complete=False))
    assert incomplete.state_at(.5, max_gap_s=2.) is None
    with pytest.raises(ValueError, match="(?i)incomplete tracks"):
        list(sampled_crossings(incomplete, ObservationPlane.axial("probe", 1.)))
    monitor = ObservationPlane.axial("monitor", 1.)
    for size in (1, 2, 3, 8192):
        assert not list(sampled_crossings(track, ObservationPlane.axial("turn", 2.), block_size=size))
        events = sampled_crossings(track, monitor, max_bracket_s=1., block_size=size)
        assert [(t, sign) for t, _, _, sign in events] == [(.5, 1), (1.5, -1)]
    line = SampledTrack([0., .5, 1., 2.], [[0, 0, z] for z in (0., 1., 1., 2.)],
                        [[0, 0, 1]]*4, TrackEnd(17, StopReason.DURATION, complete=True, stop_s=2.))
    with pytest.raises(ValueError, match="consecutive zeros"):
        list(sampled_crossings(line, monitor, block_size=1))
    from msdesign.tracing.crossings import observe_tracks
    with pytest.raises(ValueError, match="bracket"):
        observe_tracks(group, [track], [monitor], method="linear", max_bracket_s=.99)
    with pytest.raises(ValueError):
        track.velocity_m_s.setflags(write=True)
    with pytest.raises(ValueError):
        replace(track.end, stop_s=1.)
    with pytest.raises(ValueError):
        replace(track.end, loss=Loss.ABSORBED)


def test_common_track_window_preserves_request_order_and_empty_rows(tmp_path):
    from msdesign.store.codecs.tracks import read_track_windows, write_tracks
    from msdesign.tracing.motion import MotionOrigin, SampledTrack

    ids = [2**53+1, 23, 2**53]
    group = particles.ParticleRelease(physics.ion(100, 1), ids, [1]*3, [0, 2, 0], [[0]*3]*3, [[0]*3]*3)
    origin = MotionOrigin(group, "window")
    ends = tuple(TrackEnd(pid, StopReason.DURATION, complete=True, stop_s=3.) for pid in ids)
    tracks = tuple(SampledTrack([t, 3.], [[0]*3]*2, [[0]*3]*2, end, origin=origin)
                   for t, end in zip(group.time_s, ends))
    path = tmp_path / "tracks.parquet"
    write_tracks(path, group, tracks, frame="lab", basis="free")
    parts = read_track_windows(path, group, frame="lab", basis="free", ends=tuple(t.end for t in tracks),
                               particle_ids=ids[::-1], window_s=(0., 1.), quantities="position")
    assert [(p.particle_id, p.rows.tolist()) for p in parts] == [(ids[2], [0]), (23, []), (ids[0], [0])]


def test_transmission_counting():
    release, obs = counted_observation()
    with pytest.raises(ValueError):
        replace(obs.ends[0], complete=1)
    with pytest.raises(ValueError):
        obs.select(plane="exit", direction=True)
    with pytest.raises(ValueError):
        obs.select(plane="exit", direction=1, crossing=1.)
    forward = obs.select(plane="exit", direction=1)
    totals = arrival_totals(release, forward)
    task = arrival_outcomes(forward)
    assert task.failed_ids.tolist() == [41] and task.missing_ids.tolist() == [23]
    assert task.totals().bounds == (.25, .75)
    assert totals == ((3, 4.), (1, 1.), (2, 2.))
    assert totals.event_yield == .5 and totals.parent_fraction == transmission(release, forward) == .25
    with pytest.raises(ValueError, match="(?i)unique"):
        arrival_totals(release, obs)
    with pytest.raises(ValueError, match="(?i)Repeated crossings"):
        paired_arrivals(forward, forward)
    order, keys = event_sequence(obs)
    assert order == [1, 2, 0] and keys[1] == (17, ("fixture", "exit"), 1, 2)
    zero = replace(release, weight=[0, 0, 0])
    assert arrival_totals(zero, replace(forward, source=zero)).parent_fraction is None
    with pytest.raises(ValueError, match="(?i)zero-weight"):
        transmission(zero, replace(forward, source=zero))
    for rows in ([-1], [3], [True]):
        with pytest.raises(ValueError):
            event_totals(release, parent_rows=rows)
    for bad in (dict(method=""), dict(ends=obs.ends[::-1]), dict(crossing=[1, 1, 1]),
                dict(direction=[1, 1, 1]), dict(directions=[1]),
                dict(ends=(replace(obs.ends[0], stop_s=6e-6), *obs.ends[1:]))):
        with pytest.raises(ValueError):
            replace(obs, **bad)
    with pytest.raises(ValueError, match="(?i)one event"):
        obs.event_rows_in_birth_order()  # Three events for three particles, but one is absent.
    reordered = replace(obs, particle_id=release.particle_id[[2, 0, 1]], crossing=[1, 1, 1])
    assert reordered.event_rows_in_birth_order().tolist() == [1, 2, 0]
    assert obs.tof_s() == pytest.approx([3e-6, 5e-6, 6e-6])
    assert obs.select(plane=("fixture", "exit"), direction=1, crossing=2).particle_id.tolist() == [17]
    assert transmission(release, obs.select(plane="exit", direction=1, crossing=3)) == 0
    with pytest.raises(ValueError, match="(?i)Insufficient observation coverage"):
        transmission(release, replace(obs, ends=(replace(obs.ends[0], complete=False), *obs.ends[1:])))
    with pytest.raises(ValueError, match="ID"):
        transmission(release, replace(obs, particle_id=[99, 17, 17]))
    with pytest.raises(ValueError, match="(?i)population"):
        replace(obs, source=None)
    with pytest.raises(ValueError, match="(?i)population"):
        transmission(replace(release, cohort="another"), obs)
    with pytest.raises(ValueError, match="(?i)birth"):
        replace(obs, time_s=[0, 6e-6, 7e-6])


def test_paired_arrivals_preserve_missing_arms_and_birth_order():
    high = 2**53
    source = particles.ParticleRelease(physics.ion(100, 1), [high+1, high, 23, 99, 0], [3, 1, 2, 0, 4],
                                       np.arange(5)*1e-6, np.zeros((5, 3)), np.zeros((5, 3)), cohort="scan")
    plane = ObservationPlane.axial("gate", .01, "arm", radius_m=.002)

    def arrival(group, times):
        events = [(pid, t*1e-6, plane.center_m, plane.normal, 0, 1, 1) for pid, t in times.items()]
        ends = tuple(TrackEnd(pid, StopReason.DOMAIN_EXIT, complete=True) for pid in group.particle_id)
        obs = Observation.from_crossings(group, (plane,), events, ends, method="sample")
        return obs.select(plane=plane, direction=1, crossing=1)

    left = arrival(source, {23: 7, high: 6, high+1: 5})
    right = arrival(source.batch(source.particle_id[::-1]), {high+1: 8, 99: 9, high: 5})
    pairs = paired_arrivals(left, right)
    assert (pairs.members.population, pairs.members.left, pairs.members.right) == ((5, 10.), (3, 6.), (3, 4.))
    assert pairs.members.only_left_ids.tolist() == [23] and pairs.members.only_right_ids.tolist() == [99]
    assert pairs.members.neither_ids.tolist() == [0] and pairs.members.common_ids.tolist() == [high+1, high]
    assert pairs.members.left_rows.tolist() == [2, 1] and pairs.members.right_rows.tolist() == [0, 2]
    assert pairs.members.weights.tolist() == [3., 1.] and pairs.delta_time_s == pytest.approx([3e-6, -1e-6])
    with pytest.raises(ValueError, match="(?i)one event"):
        pairs.require_all()
    empty = arrival(source, {})
    assert not paired_arrivals(left, empty).members.common_ids.size
    for changed in (replace(empty, planes=(replace(plane, radius_m=.001),)),
                    replace(empty, selected_direction=-1), replace(empty, selected_crossing=2),
                    replace(empty, ends=(replace(empty.ends[0], complete=False), *empty.ends[1:])),
                    arrival(source.batch([high, high+1]), {})):
        with pytest.raises(ValueError):
            paired_arrivals(left, changed)
    for change in (dict(cohort="other"), dict(weight=source.weight[::-1]),
                   dict(time_s=source.time_s+1e-9), dict(position_m=source.position_m+.001)):
        with pytest.raises(ValueError, match="(?i)population"):
            paired_arrivals(left, arrival(replace(source, **change), {}))


def test_population_moments_keep_small_clock_spreads_and_correlations():
    t = 2.**40
    step = np.spacing(t)
    beam = moments([[t, 4], [t+step, 0], [0, 0]], weights=[1, 3, 0])
    assert beam.sample == (3, 4.) and beam.effective_count == pytest.approx(1.6)
    assert beam.mean.tolist() == [t+step, 1.]
    assert beam.sigma == pytest.approx([step*sqrt(3)/4, sqrt(3)])
    assert beam.covariance[0, 1] == pytest.approx(-.75*step)
    assert moments([3], weights=[1]).sigma.tolist() == [0.]
    with pytest.raises(ValueError):
        beam.mean.setflags(write=True)
    for w in ([1], [1, -1], [0, 0], [1, True], [np.nan, 1], [1e308, 1e308]):
        with pytest.raises(ValueError):
            moments([1, 2], weights=w)
    assert tally([1e16, 1, 1]) == tally([1, 1, 1e16])
    assert weighted_quantiles([8, 1, 4, 9], weights=[2, 1, 1, 0],
                              probabilities=[0, .5, .51, 1]).tolist() == [1, 4, 8, 8]
    assert weighted_quantiles([3, 5], weights=[1, 1], probabilities=[.5]).tolist() == [3]
    assert weighted_quantiles(np.arange(1, 101), weights=[.1]*100, probabilities=[.07, .55]).tolist() == [7, 55]
    assert weighted_quantiles([1, 2], weights=[7, 93], probabilities=[.07, 1]).tolist() == [1, 2]
    with pytest.raises(ValueError):
        weighted_quantiles([1], weights=[1], probabilities=[1.1])


def test_half_height_uses_density_background_and_an_explicit_time_origin():
    h = histogram([0, 1, 2, 3, 5], weights=[1, 2, 5, 2, 1], edges=np.arange(6.))
    assert h.sample == (5, 11.) and h.density.tolist() == [1, 2, 5, 2, 1]
    assert histogram([1, 3], weights=[2, 2], edges=[0, 1, 3]).density.tolist() == [0, 2]
    peak = half_height(h.centers*1e-9, h.density, background=1)
    assert peak.level == 3 and peak.fwhm == pytest.approx(4e-9/3, abs=1e-22)
    assert square_law_resolution(effective_time_s=20e-6, time_fwhm_s=peak.fwhm) == pytest.approx(7500)
    # A sampled 4 ns Gaussian. Changing the bins changes the interpolated width.
    errors = []
    for pitch in (1e-9, .25e-9):
        n = round(64e-9/pitch)
        x = np.arange(-n, n+1)*pitch
        profile = histogram(x, weights=np.exp(-.5*(x/4e-9)**2), edges=(np.arange(-n, n+2)-.5)*pitch)
        gaussian = half_height(profile.centers, profile.density, background=0.)
        errors.append(abs(gaussian.fwhm/gaussian_fwhm(4e-9)-1))
    assert errors[1] < 1e-4 and errors[0] > 1e-3
    for signal in ([0, 1, 1, 0], [0, 2, 1], [0, 4, 0, 3, 0], [0, 4, 3, 3.5, 0],
                   [0, 1, 1, 2, 0], [0, 0, 0], [0, np.nan, 0]):
        with pytest.raises(ValueError):
            half_height(np.arange(len(signal)), signal, background=0)
    with pytest.raises(ValueError):
        histogram([-1], weights=[1], edges=[0, 1])
    with pytest.raises(ValueError):
        square_law_resolution(effective_time_s=1., time_fwhm_s=0.)


def test_parquet_offline(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    release, obs = counted_observation()
    high = 2**53
    release = replace(release, particle_id=[high + 1, 23, high], cohort="first",
                      state_kind="flux", weight_kind="rate", weight_basis="current at entry")
    ends = tuple(replace(e, particle_id=pid) for e, pid in zip(obs.ends, release.particle_id, strict=True))
    from msdesign.tracing.terminal import State
    ends = (replace(ends[0], last=State(7e-6, (0,0,.01), (0,0,3)), stop_s=7e-6), *ends[1:])
    obs = replace(obs, source=release, particle_id=[23, high + 1, high + 1], ends=ends)
    data = tmp_path / "counted"
    write_observations(data, release, obs)
    with pytest.raises(FileExistsError):
        write_observations(data, release, obs)
    assert {file.name for file in data.iterdir()} == {"particles.parquet", "events.parquet"}
    loaded_release, loaded_obs = read_observations(data)
    loaded_release.require_same_births(release)
    assert loaded_release.cohort == "first" and loaded_obs.source is loaded_release
    with pytest.raises(ValueError, match="(?i)population"):
        read_observations(data, source=replace(release, cohort="second"))
    assert loaded_release.particle_id.tolist() == [high + 1, 23, high]
    assert loaded_obs.particle_id.tolist() == [23, high + 1, high + 1]
    assert loaded_obs.ends == obs.ends and loaded_obs.ends[-1].loss is Loss.ABSORBED
    assert loaded_obs.planes == obs.planes
    selected = loaded_obs.select(plane="exit", direction=1)
    assert transmission(loaded_release, selected) == 0.25
    _, projected = read_observations(data, source=release, plane="exit")
    assert not projected.unfiltered_two_way and projected.ends == obs.ends
    np.testing.assert_array_equal(projected.select(plane="exit", direction=1).particle_id, selected.particle_id)
    with pytest.raises(ValueError):
        read_observations(data, plane="exit", planes=obs.planes)
    with pytest.raises(ValueError, match="(?i)unknown.*ID 23.*domain_exit"):
        final_transmission(release, selected)
    loss = replace(ends[1], reason=StopReason.CONTACT, loss=Loss.ABSORBED)
    resolved = replace(selected, ends=(ends[0], loss, ends[2]))
    assert final_transmission(release, resolved) == 0.25
    other = replace(release, weight=[2, 1, 1])
    with pytest.raises(ValueError, match="(?i)population"):
        write_observations(tmp_path / "unbound", release, replace(obs, source=None))
    with pytest.raises(ValueError, match="(?i)population"):
        write_observations(tmp_path / "mismatch", other, loaded_obs)
    with pytest.raises(ValueError, match="(?i)population"):
        read_observations(data, source=other)
    code = """
import sys
for package in ('msdesign.components', 'msdesign.assemblies', 'msdesign.adapters',
                'msdesign.compute', 'msdesign.execution', 'research', 'cadquery', 'pyvista', 'matplotlib',
                'msdesign.tracing.solvers.reference', 'msdesign.tracing.solvers.field', 'scipy.integrate',
                'msdesign.store', 'msdesign.tracing', 'msdesign.particles', 'msdesign.fields'):
    sys.modules[package] = None
from msdesign.measurement.acquisition import Origin, TimeCodes
from msdesign.physics.time import SampleClock
from msdesign.analysis.spectra.formation import counts
raw = TimeCodes(Origin("run", "monitor", ("card", "ch1")), SampleClock(0., 1e-12), [1], 0, 2)
assert counts(raw, [0, 2], origin_tick=0, reference="start").values[0] == 1
assert 'msdesign.measurement.readout' not in sys.modules
del sys.modules['msdesign.particles'], sys.modules['msdesign.fields']
from msdesign.particles.streams import particle_rng
assert 0 <= particle_rng(41, 12, "release", sample_group="trial").random() < 1
from msdesign.analysis.statistics import moments
from msdesign.analysis.curves import half_height
assert half_height([-1, 0, 1], [0, 1, 0], background=0).fwhm == 1
del sys.modules['msdesign.tracing']
from msdesign.analysis.beam.passage import transmission
from msdesign.analysis.beam.comparison import paired_arrivals
del sys.modules['msdesign.store']
from msdesign.store.codecs.observations import read_observations
from msdesign.tracing.motion import MotionOrigin, SampledTrack
from msdesign.tracing.snapshots import Snapshots
from msdesign.tracing.crossings import observe_tracks
source, obs = read_observations(sys.argv[1])
selected = obs.select(plane="exit", direction=1, crossing=1)
pairs = paired_arrivals(selected, selected)
assert pairs.members.common_ids.tolist() == [2**53+1]
assert moments(pairs.delta_time_s, weights=pairs.members.weights).mean[0] == 0.
first = source.batch([obs.ends[0].particle_id])
end = obs.ends[0]
track = SampledTrack([first.time_s[0], end.stop_s], [first.position_m[0], end.last.position_m],
                     [first.velocity_m_s[0], end.last.velocity_m_s], end, origin=MotionOrigin(first, "stored"))
grid = Snapshots.from_tracks(first, [track], [end.stop_s])
from msdesign.visualization.selection import snapshot
rows = snapshot(grid, end.stop_s)
assert rows.position_m[0, 2] == .01 and rows.pick(0).particle_id == 2**53+1
assert not observe_tracks(first, [track], obs.planes, method="linear").time_s.size
from msdesign.tracing import trace_axial
from msdesign.fields.electric import AxialField
flight = trace_axial(first, AxialField([-.1, .1], [0.]), duration_s=1e-6)
assert flight.observation.ends[0].particle_id == 2**53+1
print(transmission(source, obs.select(plane="exit", direction=1)))
"""
    result = subprocess.run([sys.executable, "-c", code, str(data)], cwd=tmp_path,
                            check=True, capture_output=True, text=True)
    assert result.stdout.strip() == "0.25"
    zero = obs.select(plane="exit", direction=1, crossing=3)
    write_observations(tmp_path / "empty", release, zero)
    assert transmission(*read_observations(tmp_path / "empty")) == 0
    with monkeypatch.context() as old:
        old.setattr("msdesign.store.codecs.observations._FORMAT_VERSION", 2)
        write_observations(tmp_path / "legacy", release, zero)
    with pytest.raises(ValueError, match="(?i)version"):
        read_observations(tmp_path / "legacy")


def test_sampling_keys_and_joint_space_time():
    from msdesign.particles.sampling import sequence, uniforms
    from msdesign.physics.streams import shared_rng
    from msdesign.particles.distributions import (correlated_normal, cylinder, directions, normal,
                                                  sphere, tabulated, thermal_velocity, uniform)

    keys = dict(seed=19, sample_group="pulse-A", process="source")
    p = [2**53, 7, 2**53+1]
    whole = uniforms(p, 3, **keys)
    uniforms(p, 6, **dict(keys, process="diagnostic"))
    np.testing.assert_array_equal(whole[[2,0]], uniforms([p[2], p[0]], 3, **keys))
    assert not np.array_equal(whole[0], whole[2])
    def draw(scope, index=1, product=None):
        return shared_rng(**keys, scope=scope, index=index, product=product).random()
    assert draw("pulse") == draw("pulse")
    assert len({draw("pulse"), draw("experiment"), draw("pulse", 2),
                draw("event"), draw("event", product=0), draw("event", product=1)}) == 6
    with pytest.raises(ValueError):
        draw("pulse", product=0)
    for method in ("halton", "sobol"):
        for seed in (None, 42):
            options = dict(method=method, scramble_seed=seed)
            grid = sequence(range(128), 3, **options)
            slots = [120, 0, 1, 27]
            np.testing.assert_array_equal(sequence(slots, 3, **options), grid[slots])
    with pytest.raises(ValueError):
        sequence([1, 1], 3, method="halton")
    u = sequence(range(4096), 3, method="sobol", scramble_seed=9)
    cloud = cylinder(u, 1., 4.)
    assert np.count_nonzero(np.hypot(*cloud[:, :2].T) < .5) == 1024
    assert np.count_nonzero(cloud[:, 2] < -1.) == 1024
    assert np.count_nonzero(np.linalg.norm(sphere(u, 2.), axis=1) < 1.) == 512
    cone = directions(u[:, :2], law="cosine")
    assert np.count_nonzero(cone[:, 2] > .5) == 3072
    assert np.all(uniform(u, [1,2,3], [1,4,5])[:, 0] == 1.)
    np.testing.assert_allclose(normal([0., .5], lower=0.), [0., .6744897501960817])
    np.testing.assert_allclose(tabulated([.1, .6], [0,1,2,4], [0,.2,.2,1]), [.5,3.])
    with pytest.raises(ValueError):
        normal([1.])
    v = thermal_velocity([[0, .5, 1]], physics.ion(100,1), 0., drift_m_s=(3,2,1))
    np.testing.assert_array_equal(v, [[3,2,1]])
    x = correlated_normal(u, [1,2,0], [[1,-2,0],[-2,4,0],[0,0,0]])
    np.testing.assert_allclose(x[:, 0]+.5*x[:, 1], 2., atol=1e-13)
    np.testing.assert_allclose(x.mean(axis=0), [1.,2.,0.], atol=.002)
    np.testing.assert_allclose(np.cov(x.T, ddof=0), [[1,-2,0],[-2,4,0],[0,0,0]], atol=.02)
    with pytest.raises(ValueError):
        correlated_normal(u[:, :2], [0,0], [[1e-20,2e-6],[2e-6,1e8]])


def test_probes_weight_and_joint_rows(tmp_path):
    from msdesign.particles.provenance import resample_rows
    from msdesign.particles.release import reference_probes
    from msdesign.store.codecs.births import read_births, write_births

    center = source(physics.ion(100, 1), birth=3e-7, vz=100.)
    energy = center.species.mass_kg*5000
    probes = reference_probes(center, cohort="focus", particle_ids=[17,18,19],
                              offsets_m=[[0,0,0], [.001,0,0], [-.001,0,0]],
                              energy_changes_j=[0, .1*energy, -.1*energy])
    np.testing.assert_allclose(probes.velocity_m_s[:,2], 100*np.sqrt([1,1.1,.9]))
    with pytest.raises(ValueError, match="(?i)diagnostic"):
        event_totals(probes, parent_rows=[0, 1])
    a = particles.ParticleRelease(center.species, [2**53+1, 4], [1., 1.], [3, 5],
                                  [[0,0,7], [0,0,2]], [[0,0,-1], [0,0,3]], cohort="measured")
    b = a.reweighted([4, 2**53+1], [3, 1], basis="inverse probability")
    assert b.weight.tolist() == [1, 3] and np.all(a.weight == 1)
    with pytest.raises(ValueError):
        a.reweighted([4], [3], basis="incomplete")
    with pytest.raises(ValueError):
        replace(a, weight_kind="rate")
    with pytest.raises(ValueError):
        a.require_same_births(replace(a, velocity_m_s=a.velocity_m_s[::-1]))
    result = resample_rows(b, [.1, .74, .75], cohort="copies", particle_ids=[11,2,3])
    assert result.original_ids.tolist() == [4, 4, 2**53+1]
    assert result.sample.weight.tolist() == [1, 1, 1]
    assert result.sample.velocity_m_s[:,2].tolist() == [3, 3, -1]
    with pytest.raises(ValueError, match="(?i)joint state"):
        replace(result, sample=replace(result.sample, time_s=[5,3,5]))
    path = tmp_path/"copies.parquet"
    write_births(path, result, frame="oa-entrance", basis="measured, reweighted")
    with pytest.raises(ValueError, match="(?i)original resampling population"):
        read_births(path, original=a)
    restored, frame, basis = read_births(path, original=b)
    assert (frame, basis) == ("oa-entrance", "measured, reweighted")
    restored.sample.require_same_births(result.sample)
    np.testing.assert_array_equal(restored.original_ids, result.original_ids)


def test_correlated_oa_drift_preserves_focus_until_rows_are_shuffled():
    # Identical position and velocity histograms do not imply identical TOF.
    bunch = particles.ParticleRelease(physics.ion(100, 1), [13, 7], [1., 1.], [1e-6]*2,
                                      [[0,0,.001], [0,0,.003]], [[0,0,2000], [0,0,1000]],
                                      state_kind="cloud")
    def arrivals(beam):
        drift = AxialField([0, .01], [0.])
        plane = ObservationPlane.axial("focus", .005)
        obs = tracing.trace_axial_reference(beam, drift, planes=(plane,), duration_s=6e-6).observation
        return np.sort(obs.time_s)

    np.testing.assert_allclose(arrivals(bunch), [3e-6,3e-6], rtol=1e-9)
    np.testing.assert_allclose(arrivals(replace(bunch, velocity_m_s=bunch.velocity_m_s[::-1])),
                               [2e-6,5e-6], rtol=1e-9)

