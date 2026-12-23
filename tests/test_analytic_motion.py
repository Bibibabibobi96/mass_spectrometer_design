"""Independent flight and sampling references, in SI."""

from dataclasses import replace
from math import pi, sqrt

import numpy as np
import pytest

from msdesign.fields.drive import PulseDrive, StaticDrive
from msdesign.fields.electric import AxialVoltages, UniformField
from msdesign.analysis.motion import (common_intervals, compare_motion, event_shift, first_departure,
                                      force_effects, force_on_track, integrate_impulse,
                                      local_increments, motion_balance)
from msdesign.fields.query import FieldSample, FieldStatus, Readings
from msdesign.geometry.placement import Placement
from msdesign.geometry.shapes import ObservationPlane, RadialSurface, RoundSide
from msdesign.particles.release import ParticleRelease
from msdesign.physics.kinematics import (cyclotron_angular_frequency_rad_s, electrostatic_work_j,
                                          gyroradius_m, kinetic_energy_j, momentum_kg_m_s, speed_m_s)
from msdesign.physics.species import Species, electron
from msdesign.tracing import trace_axial, trace_field
from msdesign.tracing.boundaries import Wall
from msdesign.tracing.snapshots import SampleStatus, Snapshots
from msdesign.tracing.solvers.intersections import first_gyro_crossing, uniform_crossings
from msdesign.tracing.solvers.uniform import UniformMotion, advance_uniform
from msdesign.tracing.motion import MotionOrigin, SampledTrack
from msdesign.tracing.terminal import BoundaryKind, State, StopReason, TrackEnd


ZERO = (0., 0., 0.)
UNIT = Species("reference", 1., 1.)


def uniform(e=ZERO, b=ZERO):
    return UniformField(FieldSample(FieldStatus.VALID, e, b))


def beam(initial, species=UNIT):
    return ParticleRelease(species, [2**53+1], [1.], [initial.time_s],
                           [initial.position_m], [initial.velocity_m_s])


def history(t, x, v, trial):
    source = beam(State(0., ZERO, ZERO))
    end = TrackEnd(2**53+1, StopReason.DURATION, complete=True, stop_s=t[-1])
    return SampledTrack(t, np.outer(x, [1, 0, 0]), np.outer(v, [1, 0, 0]), end,
                        origin=MotionOrigin(source, trial))


def test_motion_windows_event_clock_and_first_temporary_departure():
    a = history([0, 1, 2, 5, 6], [0, 1, 4, 25, 36], [0, 2, 4, 10, 12], "a")
    b = history([0, .5, 1, 1, 2, 5, 6], [0, .25, 1, 1, 2, 5, 6], [0, 1, 2, 1, 1, 1, 1], "b")
    assert common_intervals(a, b, max_gap_s=1) == ((0, 1), (1, 2), (5, 6))
    assert b.window_rows(1, 1).tolist() == [2, 3]
    options = dict(time_s=[0, .5, 1, 2, 3, 5, 6, 7], side="after")
    exact = compare_motion(a, b, **options)
    assert exact.reference_rows.tolist() == [0, -2, 1, 2, -2, 3, 4, -2]
    smooth = compare_motion(a, b, max_gap_s=1, method="hermite", **options)
    assert smooth.reference_rows[1] == -1 and smooth.candidate_rows[2] == 3
    assert smooth.position_m[:4, 0].tolist() == [0, 0, 0, -2]
    assert smooth.velocity_m_s[:4, 0].tolist() == [0, 0, -1, -3]
    result = first_departure(smooth.position_m, limit=1, error=1)
    assert result == (3, 3, 3, 5, 2, 4, (5, 7), ((3, 4), (5, 7)))
    assert first_departure([0, -.1, 2, 0], limit=1) == (1, None, 2, None, 1, None, (0, 4), ((2, 3),))
    assert first_departure([0, np.nan, 2], limit=1).previous_within is None
    assert b.state_at(1, side="before").velocity_m_s[0] == 2
    _, speed, rows = b.states_at([1., 3., 6.5], side="before", max_gap_s=1., with_rows=True)
    assert speed[0, 0] == 2. and rows.tolist() == [2, -2, -2]
    shift = event_shift(a, b, reference_s=1.5, candidate_s=2, max_gap_s=1, method="hermite")
    assert (shift.time_s, shift.simultaneous_m[0], shift.timing_m[0]) == (.5, -.75, .5)
    assert shift.total_m[0] == -.25
    for start, stop in ((.5, 2), (2, 5)):
        with pytest.raises(ValueError):
            event_shift(a, b, reference_s=start, candidate_s=stop, max_gap_s=1)
    changed = replace(b.origin.source, weight=[2])
    with pytest.raises(ValueError):
        compare_motion(a, replace(b, origin=MotionOrigin(changed)), **options)


def test_integrated_force_identity_discrete_kick_and_moving_axes():
    # F = 6t, unit mass, instantaneous +2 at t = 1. Final x = 2**3 + 2.
    tr = history([0, 1, 1, 2], [0, 1, 1, 10], [0, 3, 5, 14], "kick")
    e = Readings("electric_v_m", "ramp", tr.position_m, tr.time_s,
                 np.outer(tr.time_s, [6, 0, 0]), source="integration",
                 sample_key=tr.origin.sample_key(tr.particle_id))
    force = force_on_track(tr, electric=e, magnetic=None, charge_c=1.)
    birth = tr.origin.source.birth_digest
    for other in (replace(e, sample_key=None), replace(e, sample_key=("kick", birth, 2**53)),
                  replace(e, sample_key=("kick", "sibling", tr.particle_id)),
                  replace(e, sample_key=("next", birth, tr.particle_id)), replace(e, time_s=tr.time_s+.1)):
        with pytest.raises(ValueError):
            force_on_track(tr, electric=other, magnetic=None, charge_c=1.)
    data = tr.time_s, tr.position_m, tr.velocity_m_s, force
    for limit, jumps in [(1., None), (.5, [[2, 0, 0]])]:
        with pytest.raises(ValueError):
            motion_balance(*data, mass_kg=1., max_gap_s=limit, jumps_n_s=jumps)
    result = motion_balance(*data, mass_kg=1., max_gap_s=1., jumps_n_s=[[2, 0, 0]])
    assert not result.momentum_residual_n_s.any() and not result.position_residual_m.any()
    assert result.force_m[-1, 0] == 8 and result.discrete_m[-1, 0] == 2
    frames = [Placement(np.eye(3), ZERO), Placement([[0, -1, 0], [1, 0, 0], [0, 0, 1]], ZERO)]
    moving, turning = local_increments([[1, 0, 0]]*2, frames)
    assert not moving.any() and turning.tolist() == [[-1., -1., 0.]]


def test_cross_evaluate_both_fields_at_both_states_without_propagation():
    a = history([0, 1, 2], [0, 1, 4], [0, 2, 4], "a")
    b = history([0, 1, 2], [0, 2, 8], [0, 4, 8], "b")

    def field(track, scale):
        return (Readings("electric_v_m", str(scale), track.position_m, track.time_s,
                         scale*(track.position_m+[1, 0, 0])), None)

    arms = dict(aa=field(a, 1), ba=field(a, 3), ab=field(b, 1), bb=field(b, 3))
    effects = force_effects(a, b, **arms)
    sparse = history([0, 2], [0, 8], [0, 8], "b")
    with pytest.raises(ValueError, match="common clock"):
        force_effects(a, sparse, **arms)
    reduced = force_effects(a, sparse, time_s=a.time_s, max_gap_s=2, method="hermite", **arms)
    np.testing.assert_equal(effects.interaction, reduced.interaction)
    assert effects.first[:, 0].tolist() == [2, 4, 10]
    assert effects.second[:, 0].tolist() == [0, 1, 4]
    assert effects.interaction[:, 0].tolist() == [0, 2, 8]
    assert integrate_impulse(a.time_s, sum(effects), max_gap_s=1)[-1, 0] == 19
    with pytest.raises(ValueError):
        force_effects(a, b, **dict(arms, ab=arms["aa"]))
    with pytest.raises(ValueError):
        force_effects(a, b, **dict(arms, ab=arms["bb"]))
    with pytest.raises(ValueError, match="independently"):
        force_effects(a, b, **{k: (replace(e, source="integration"), None) for k, (e, _) in arms.items()})
    part = Readings("electric_v_m", "a", a.position_m[::2], [0, 2], a.velocity_m_s[::2])
    assert force_on_track(a, electric=part, magnetic=None, charge_c=1., rows=[0, 2]).shape == (2, 3)
    with pytest.raises(ValueError):
        force_on_track(a, electric=part, magnetic=None, charge_c=1.)
    with pytest.raises(ValueError):
        force_on_track(a, electric=None, magnetic=None, charge_c=1.)


def test_signed_work_and_momentum():
    e = electron()
    work = electrostatic_work_j(e, (0., 10.), (70., -60.))
    np.testing.assert_allclose(work, np.array([70., -70.])*1.602176634e-19, rtol=2e-15, atol=0)
    v = speed_m_s(e, work[0])
    assert kinetic_energy_j(e, -v) == pytest.approx(work[0], abs=0, rel=3e-16)
    np.testing.assert_allclose(momentum_kg_m_s(e, [[0, 0, v]])[0, 2], sqrt(2*e.mass_kg*work[0]))
    assert kinetic_energy_j(UNIT, [[3, 4, 0], [1, 0, 0]]).tolist() == [12.5, .5]


@pytest.mark.parametrize("charge", [-1, 1])
def test_long_phase_and_velocity_selection(charge):
    ion = Species("reference", 1., charge)
    b = (0., 0., 2.)
    start = State(3., ZERO, (3., 0., 4.))
    assert cyclotron_angular_frequency_rad_s(ion, b) == 2*charge
    assert gyroradius_m(ion, start.velocity_m_s, b) == 1.5
    dt = (10000+.25)*pi
    orbit = UniformMotion(start, ion, uniform(b=b), dt)
    end = orbit.state_at(orbit.end_s)
    assert end.position_m == pytest.approx((1.5, -1.5*charge, 4*dt), abs=3e-11)
    assert end.velocity_m_s == pytest.approx((0, -3*charge, 4), abs=3e-11)
    assert kinetic_energy_j(ion, end.velocity_m_s) == pytest.approx(12.5)
    with pytest.raises(ValueError):
        orbit.state_at(np.nextafter(orbit.end_s, np.inf))
    selector = uniform((0, 6, 0), b)
    straight = advance_uniform(start, ion, selector, duration_s=1.2)
    assert straight.position_m == pytest.approx((3.6, 0., 4.8))
    assert straight.velocity_m_s == pytest.approx(start.velocity_m_s)
    # From rest an entire gyration leaves the same signed E cross B drift.
    drift = advance_uniform(State(0., ZERO, ZERO), ion, selector, duration_s=pi)
    assert drift.position_m == pytest.approx((3*pi, 0, 0), abs=2e-14)


def test_oblique_magnetic_deflection_and_small_field_limit():
    start = State(.125, (1., 2., 3.), (-3., 2., 1.))
    e = (4., 1., -2.)
    field = uniform(e, (1., 2., -3.))
    orbit = UniformMotion(start, UNIT, field, 2.)
    result = trace_field(beam(start), field, magnetic_field=field, duration_s=2.,
                         max_step_s=.25, retain_dense=True)
    times = [.125, .126, .75, 1.3, 2.125]
    frames = Snapshots.from_motion(result, times, velocity_side="after")
    assert result.tracks is None and frames.evaluation == "dense"
    for t, p, v in zip(times, frames.position_m[:, 0], frames.velocity_m_s[:, 0], strict=True):
        expected = orbit.state_at(t)
        assert p == pytest.approx(expected.position_m, abs=1e-8)
        assert v == pytest.approx(expected.velocity_m_s, abs=1e-8)
        assert kinetic_energy_j(UNIT, expected.velocity_m_s) == pytest.approx(
            7 + np.subtract(expected.position_m, start.position_m) @ e)
    for b in (ZERO, (1e-18, 0., 0.)):
        end = advance_uniform(start, UNIT, uniform(e, b), duration_s=2.)
        assert end.position_m == pytest.approx((3., 8., 1.), abs=1e-14)
    with pytest.raises(ValueError, match="both E and B"):
        advance_uniform(start, UNIT, UniformField(FieldSample(FieldStatus.VALID, e)), duration_s=1.)
    with pytest.raises(ArithmeticError):
        advance_uniform(start, UNIT, field, duration_s=1e-20)


def test_wait_accelerate_and_coast_across_coincident_spatial_and_temporal_edges():
    initial = State(1., ZERO, ZERO)
    # a=2 between absolute t=2 and t=3. The first grid is reached at switch-off.
    axial = AxialVoltages([0., 1., 2., 3., 4.], (PulseDrive(2., 2., 3.),)+(StaticDrive(0.),)*4)
    monitors = tuple(ObservationPlane.axial(str(z), z) for z in [1., 2., 3.])
    options = dict(planes=monitors, stop_s=4.)
    for result in (trace_axial(beam(initial), axial, **options),
                   trace_field(beam(initial), axial, max_step_s=3., retain_dense=True, **options)):
        frames = Snapshots.from_motion(result, [1.5, 2., 2.5, 3., 3.5, 4.], velocity_side="after")
        assert frames.position_m[:, 0, 2] == pytest.approx([0., 0., .25, 1., 2., 3.])
        assert frames.velocity_m_s[:, 0, 2] == pytest.approx([0., 0., 1., 2., 2., 2.])
        assert result.observation.time_s == pytest.approx([3., 3.5, 4.])


def test_retained_intervals_do_not_continue_through_a_reflection(tmp_path):
    from msdesign.store.codecs.snapshots import read_snapshots, write_snapshots

    source = beam(State(.5, ZERO, (0., 0., 1.)))
    plane = ObservationPlane.axial("mirror", 1.)
    wall = Wall(plane, BoundaryKind.WALL, "reflect")
    result = trace_field(source, uniform(), duration_s=2., max_step_s=2., boundaries=(wall,),
                         retain_dense=True, sample_times_s={2**53+1: []})
    t = result.contacts[0].incident.time_s
    times = [.25, .5, t, 2., 2.5, 3.]
    for side, sign in (("before", 1.), ("after", -1.)):
        frames = Snapshots.from_motion(result, times, velocity_side=side)
        assert frames.status[0, 0] == SampleStatus.NOT_BORN
        assert frames.status[-1, 0] == SampleStatus.NOT_COMPUTED
        assert frames.velocity_m_s[2, 0, 2] == sign
        assert frames.position_m[3, 0, 2] == pytest.approx(.5, abs=1e-14)
    with pytest.raises(ValueError, match="interpolation"):
        Snapshots.from_motion(result, times, max_gap_s=2.)
    samples = Snapshots.from_tracks(source, result.tracks, times, max_gap_s=2.)
    assert samples.interpolated[:, 0].tolist() == [False, False, False, True, False, False]
    binding = dict(frame="experiment", basis="free reflection")
    for item in (frames, samples):
        path = tmp_path / (item.evaluation+".parquet")
        write_snapshots(path, item, **binding)
        saved = read_snapshots(path, source, ends=item.ends, quantities="position", times_s=[t, 2.], **binding)
        assert saved.evaluation == item.evaluation
        np.testing.assert_equal(saved.interpolated, item.at_times([t, 2.]).interpolated)


def test_directed_parabolic_and_straight_contacts_include_returns_but_not_touches():
    motion = UniformMotion(State(2., ZERO, (0., 0., 2.)), UNIT, uniform((0, 0, -2)), 2.)
    for surface in (ObservationPlane.axial("probe", .75), RadialSurface("sphere", ZERO, .75)):
        forward, backward = uniform_crossings(motion, surface)
        assert [forward.time_s, backward.time_s] == pytest.approx([2.5, 3.5])
        assert [forward.velocity_m_s[2], backward.velocity_m_s[2]] == pytest.approx([1., -1.])
    assert not uniform_crossings(motion, RadialSurface("touch", ZERO, 1.))
    # C1-0 dimensions, with forces deliberately removed for this geometrical reference.
    ray = UniformMotion(State(0., (.0085, .008, .003), (20000., 0., 0.)), UNIT, uniform(), 1.e-7)
    rod = RadialSurface("rod", (.012296, .008, .003), .002296, (0., 0., 1.))
    hit, = uniform_crossings(ray, rod)
    assert hit.time_s == pytest.approx(75e-9, abs=1e-21)
    assert hit.position_m[0] == pytest.approx(.010, abs=1e-17)
    for radius, count in ((.0004, 0), (.0005, 1)):
        plate = ObservationPlane("hole", (.010, .0085, .003), normal=(1., 0., 0.), radius_m=radius)
        assert len(uniform_crossings(ray, plate)) == count


def test_gyro_circle_angle_matches_first_contact_even_with_a_later_return():
    start = State(0., ZERO, (1., 0., .5))
    magnet = uniform(b=(0., 0., 1.))
    orbit = UniformMotion(start, UNIT, magnet, 8.)
    plane = ObservationPlane("cut", (.5, 0., 0.), normal=(1., 0., 0.))
    tube = RadialSurface("wall", ZERO, 1., (0., 0., 1.))
    for surface, angle in ((plane, pi/6), (tube, pi/3)):
        hit = first_gyro_crossing(orbit, surface)
        assert hit.time_s == pytest.approx(angle, abs=1e-14)
        wall = Wall(surface, BoundaryKind.WALL, "stop")
        trace = trace_field(beam(start), magnetic_field=magnet, max_step_s=2.,
                            duration_s=8., boundaries=(wall,))
        assert trace.contacts[0].incident.time_s == pytest.approx(angle, abs=1e-9)
    short = RoundSide(ObservationPlane.axial("later", 2., radius_m=1.), 1.)
    assert first_gyro_crossing(orbit, short).time_s == pytest.approx(5*pi/3, abs=1e-14)
    assert first_gyro_crossing(orbit, RadialSurface("tangent", ZERO, 2., (0., 0., 1.))) is None
    with pytest.raises(ValueError):
        uniform_crossings(orbit, tube)
