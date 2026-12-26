from dataclasses import replace

import numpy as np
import pytest

from msdesign.adapters.simion import read_flight
from msdesign.adapters.simion.inputs import birth_binding
from msdesign.analysis.beam.passage import final_transmission, transmission
from msdesign.assemblies.designs.coaxial_oa_tof import coaxial_example
from msdesign.compute.coaxial_oa_tof import arrival_slope
from msdesign.analysis.optics.focus import sample_focus
from msdesign.components.orthogonal_accelerator import axial_accelerator
from msdesign.components.orthogonal_accelerator.focusing import static_exit
from msdesign.components.ion_mirror.gridded import GriddedMirror
from msdesign.fields.drive import PulseDrive, StaticDrive
from msdesign.fields.electric import AxialField, AxialVoltages
from msdesign.geometry.shapes import ObservationPlane
from msdesign.particles import ParticleRelease
from msdesign.physics import ion
from msdesign.tracing import trace_axial, trace_axial_reference
from msdesign.tracing.terminal import StopReason
from research.oa_time_focus.run import demonstration, historical


def release(z, v, *, x=0., t=0., charge=1):
    return ParticleRelease(species=ion(100., charge), particle_id=[19], weight=[2.5],
                            time_s=[t], position_m=[[x, 0., z]], velocity_m_s=[[0., 0., v]])


def test_voltage_candidates_keep_original_instrument_and_rederive_fields():
    instrument, source = demonstration()
    oa, mirror = instrument.design.accelerator, instrument.design.mirror
    repeller = ("oa", "repeller")
    backplate = ("mirror", "backplate")
    table = instrument.drives
    for mapping in (table.channels, table.wiring.rows, table.wiring.rows[backplate].gains):
        with pytest.raises(TypeError):
            mapping[repeller] = 101.
    def ez(case, z):
        return case.axial_inputs()["field"].sample([0., 0., z], 3e-6).electric_v_m[2]
    assert ez(instrument, .001) == 6000. and ez(instrument, .15) == pytest.approx(-2000.)
    changes = {backplate: StaticDrive(240)}
    stronger = replace(instrument, drives=table.updated(changes))
    changes.clear()
    ring = ("mirror", "stage1_ring_1")
    assert stronger.design is instrument.design
    assert ez(stronger, .15) == pytest.approx(-2400.) and stronger.drives.voltages_v(0)[ring] == 60.
    assert ez(instrument, .15) == pytest.approx(-2000.) and table.voltages_v(0)[ring] == 50.
    with pytest.raises(ValueError):
        replace(mirror, ring_counts=(True,))
    with pytest.raises(ValueError):
        replace(mirror, stages_m=(.05, .05))
    with pytest.raises(ValueError):
        table.updated({("oa", "typo"): StaticDrive(10)})
    with pytest.raises(ValueError):
        table.updated({ring: StaticDrive(10)})

    def arrival(case):
        trace = trace_axial(source, stop_s=60e-6, **case.axial_inputs())
        return trace.observation.select(plane=("detector", "incident"), direction=-1).time_s

    original = arrival(instrument)
    change = {repeller: replace(table.channels[repeller], amplitude_v=101)}
    candidate = replace(instrument, drives=table.updated(change))
    assert ez(candidate, .001) == 6200. and ez(instrument, .001) == 6000.
    assert len(original) == 3 and np.all(arrival(candidate) != original)
    np.testing.assert_array_equal(arrival(instrument), original)
    # The OA exit and the mirror entrance are the two boundaries of the same drift.
    biased = replace(instrument, drives=table.updated({("oa", "exit_grid"): StaticDrive(10)}))
    field = trace_axial(source, stop_s=60e-6, **biased.axial_inputs()).field
    width = field.edges_m[4]-field.edges_m[3]
    assert field.sample([0., 0., field.edges_m[3]], 0.).electric_v_m[2] == pytest.approx(10/width)
    assert field.sample([0., 0., field.edges_m[-1]], 0.).electric_v_m[2] == pytest.approx(-2000.)
    assert field.sample([0., 0., field.edges_m[-1]+.01], 0.).electric_v_m is None


def test_boundary_launch_uses_force_at_actual_clock_without_zero_time_switches():
    source = release(0., 0.)
    plane = ObservationPlane.axial("out", .0005)
    edges = [-.001, 0., .001]
    for values in ([-100, 100], [100, -100], [0, 100]):
        field = AxialField(edges, values)
        with pytest.raises(ValueError, match="(?i)accelerations"):
            trace_axial(source, field, planes=(plane,), stop_s=1e-5)
        with pytest.raises(ValueError, match="(?i)accelerations"):
            trace_axial_reference(source, field, planes=(plane,), stop_s=1e-5)

    for z, sign, strength in ((0., 1, 200.), (0., -1, 100.), (.001, -1, 200.)):
        field = AxialField(edges, [sign*100., sign*200.])
        target = replace(plane, center_m=(0., 0., z+sign*.0005))
        births = release(z, 0.)
        exact = trace_axial(births, field, planes=(target,), stop_s=1e-5)
        ref = trace_axial_reference(births, field, planes=(target,), stop_s=1e-5).observation
        expected = np.sqrt(.001 / (strength * births.species.charge_to_mass_c_kg))
        assert exact.observation.time_s == pytest.approx([expected], abs=1e-14)
        assert ref.time_s == pytest.approx([expected], abs=1e-14)

    flat = AxialField(edges, [0., 0.])
    waiting = trace_axial(source, flat, planes=(plane,), stop_s=1e-5)
    assert waiting.observation.ends[0].stop_s == 1e-5 and len(waiting.segments) == 1
    assert not len(waiting.observation.time_s)
    reference = trace_axial_reference(source, flat, planes=(plane,), stop_s=1e-5)
    assert reference.observation.ends == waiting.observation.ends
    drives = (PulseDrive(-.2, 2e-6, 9e-6), PulseDrive(-.1, 2e-6, 9e-6), StaticDrive(0))
    field = AxialVoltages(edges, drives)
    assert field.breaks_s == (2e-6, 9e-6)
    with pytest.raises(ValueError, match="(?i)axial boundary"):
        AxialVoltages(edges, drives[:-1])
    trace = trace_axial(source, field, planes=(replace(plane, center_m=(0., 0., -.0005)),), stop_s=1e-5)
    assert trace.segments[0].end_s == 2e-6 and trace.segments[1].zone == 0
    assert all(s.end_s > s.start_s for s in trace.segments)
    assert trace.observation.direction.tolist() == [-1]
    with pytest.raises(ValueError, match="(?i)accelerations"):
        opposed = AxialVoltages(edges, (StaticDrive(0), drives[1], StaticDrive(0)))
        trace_axial(source, opposed, planes=(plane,), stop_s=1e-5)


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_reflection_oracle_tangent_and_reentry(tracer):
    mirror = GriddedMirror(stages_m=(.08,))
    source = release(-.1, 13891.388135)
    tangent_z = source.velocity_m_s[0,2]**2/(2*2000*source.species.charge_to_mass_c_kg)
    tangent = ObservationPlane.axial("touch", tangent_z)
    face = ObservationPlane.axial("incident", -.1, "detector")
    result = tracer(source, mirror.field(mirror.static_drives((0., 160.)), upstream_m=.1), planes=(*mirror.planes, tangent, face),
                    stop_s=40e-6, end_electrodes=(mirror.backplate,))
    obs = result.observation
    detector = obs.select(plane=("detector", "incident"), direction=-1, crossing=1)
    assert detector.time_s[0] == pytest.approx(28.794818496e-6, abs=2e-10)
    assert detector.velocity_m_s[0,2] == pytest.approx(-13891.388135, abs=2e-4)
    turn = result.turns[0]
    assert turn.state.time_s == pytest.approx(14.397409248e-6, abs=2e-10)
    assert turn.state.position_m[2] == pytest.approx(.05, abs=1e-7)
    assert not len(obs.select(plane=face, direction=1).time_s)
    assert not len(obs.select(plane="touch", direction=1).time_s)
    assert not len(obs.select(plane="touch", direction=-1).time_s)
    assert len(obs.select(plane="entrance", direction=1).time_s) == 1
    assert len(obs.select(plane="entrance", direction=-1).time_s) == 1


@pytest.mark.parametrize(("energy", "turn_zone"), [(60.,1),(170.,2),(250.,None)])
def test_two_stages_and_backplate(energy, turn_zone):
    mirror = GriddedMirror(stages_m=(.05,.05))
    species = ion(100.,1)
    source = release(-.1, np.sqrt(2*energy*species.charge_to_mass_c_kg))
    reference = ObservationPlane.axial("incident", -.1, "detector")
    result = trace_axial(source, stop_s=1e-4,
                         **mirror.axial_inputs(drives=mirror.static_drives((0., 100., 200.)), upstream_m=.1, planes=(reference,)))
    if turn_zone is None:
        assert result.observation.ends[0].reason is StopReason.CONTACT
        assert result.observation.ends[0].boundary.target == ("mirror", "backplate")
        assert result.observation.ends[0].status == "stopped"
        assert result.observation.ends[0].loss is None
        assert result.observation.ends[0].last.position_m[2] == pytest.approx(.1)
        detector = result.observation.select(plane=("detector", "incident"), direction=-1)
        assert not len(detector.time_s)
        with pytest.raises(ValueError, match="(?i)unknown.*contact"):
            final_transmission(source, detector)
    else:
        assert result.turns[0].zone == turn_zone


@pytest.mark.parametrize(("x", "count"), [(.01, 1), (.01001, 0)])
def test_effective_radius(x, count):
    from msdesign.components.collector.collector import PlanarCollector
    from msdesign.geometry.solids import Cylinder
    mirror = GriddedMirror(stages_m=(.08,))
    face = PlanarCollector(Cylinder(.01, .001)).planes[0]
    face = replace(face, center_m=(0., 0., -.1))
    result = trace_axial(release(-.1, 13891.388135, x=x), stop_s=40e-6,
                         **mirror.axial_inputs(drives=mirror.static_drives((0.,160.)), upstream_m=.1, planes=(face,), stop_on=(face.key, -1)))
    assert len(result.observation.select(plane=("detector", "incident"), direction=-1).time_s) == count
    assert result.observation.ends[0].reason == (StopReason.PLANE if count else StopReason.DOMAIN_EXIT)


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_coincident_backplate_contact_records_crossing_and_does_not_infer_absorption(tracer):
    field = AxialField([0., .01], [0.])
    plane = ObservationPlane.axial("watch", .01, "rear")
    source = release(.005, 1000.)
    for stop in (None, (plane.key, 1)):
        trace = tracer(source, field, planes=(plane,), stop_s=1e-5,
                       end_electrodes=(replace(plane, name="plate"),), stop_on=stop)
        end, = trace.observation.ends
        assert end.reason is StopReason.CONTACT and end.loss is None
        assert end.boundary.target == ("rear", "plate") and end.boundary.basis == "model"
        assert end.last.time_s == end.stop_s == trace.observation.time_s[0]
        assert trace.segments[0].state_at(end.stop_s) == end.last
        with pytest.raises(ValueError, match="(?i)extrapolate"):
            trace.segments[0].state_at(1e-5)
        assert final_transmission(source, trace.observation.select(plane=plane, direction=1)) == 1.


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_directed_stop_and_downstream_outcome(tracer):
    source = release(.008, -1000.)
    field = AxialField([0., .01], [0.])
    planes = (ObservationPlane.axial("detector", .006, "first"), ObservationPlane.axial("detector", .005, "second"),
              ObservationPlane.axial("coincident", .005), ObservationPlane.axial("later", .004))

    def trace(stop_on=None, observed=planes):
        return tracer(source, field, planes=observed, stop_s=6e-6, stop_on=stop_on)

    for stop in (None, (("second", "detector"), 1)):
        full = trace(stop)
        assert full.observation.ends[0].stop_s == 6e-6
        assert final_transmission(source, full.observation.select(plane="later", direction=-1)) == 1.
    for name in ("detector", "probe"):
        observed = (planes[0], replace(planes[1], name=name), *planes[2:])
        stopped = trace((("second", name), -1), observed)
        assert stopped.observation.time_s == pytest.approx([2e-6, 3e-6, 3e-6])
        assert stopped.observation.ends[0].stop_s == stopped.observation.time_s[-1]
        assert stopped.observation.ends[0].reason == StopReason.PLANE
        later = stopped.observation.select(plane="later", direction=-1)
        assert transmission(source, later) == 0.
        with pytest.raises(ValueError, match="(?i)unknown.*ID 19.*plane"):
            final_transmission(source, later)
    with pytest.raises(ValueError, match="(?i)ambiguous"):
        trace(("detector", -1))
    with pytest.raises(ValueError, match="(?i)direction"):
        trace((("second", "detector"), 0))


def test_oa_divided_energy_focus_and_signed_particle():
    oa = axial_accelerator(edges_m=(0., .005, .01, .02))
    drives = {p.name: StaticDrive(v) for p, v in zip(oa.planes, (100.,70.,70.,0.), strict=True)}
    q_m = ion(100.,1).charge_to_mass_c_kg
    positions = np.array([.001999, .002, .002001])
    time, speed = [], []
    for z in positions:
        result = trace_axial(release(z, 0.), stop_s=20e-6, **oa.axial_inputs(drives=drives))
        exit = result.observation.select(plane="exit_grid", direction=1)
        time.append(exit.time_s[0])
        speed.append(exit.velocity_m_s[0,2])
        assert speed[-1]**2 == pytest.approx(2*q_m*(100.-6000*z))
    focus = sample_focus(positions, time, speed, weights=np.ones(3))[0].distance_m
    theory = static_exit(oa, ion(100, 1), potentials_v=(100., 70., 70., 0.), birth_z_m=.002,
                         birth_vz_m_s=0, birth_time_s=0, variable="position", order=2)
    assert theory.focus.distance_m == pytest.approx(-.01964035, abs=1e-8)
    assert theory.focus.distance_m == pytest.approx(focus, abs=1e-8)
    assert theory.gap_times_s[0, 1] == pytest.approx(.005/np.sqrt(2*q_m*18))
    assert abs(np.polyfit(positions, np.array(time)+focus/np.array(speed),1)[0]) < 1e-12
    assert sample_focus([0.,1.], [1.,2.], [1.,.5], weights=[1.,1.])[0].distance_m == -1.
    negative = trace_axial(release(.002, 500., charge=-1), stop_s=20e-6, **oa.axial_inputs(drives=drives))
    assert negative.turns[0].state.position_m[2] < .005
    assert not len(negative.observation.select(plane="intermediate_grid_1", direction=1).time_s)


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_virtual_oa_focus_from_two_positive_accelerations(tracer):
    oa = axial_accelerator(edges_m=(0., .002, .014))
    drives = {p.name: StaticDrive(v) for p, v in zip(oa.planes, (50., 30., 0.), strict=True)}
    # 1 mm remaining in the first gap, a1/a2=4, v2/v1=2 at the central birth.
    z = np.array([.0009999, .001, .0010001])
    arrivals = [tracer(release(x, 0.), stop_s=4e-6, **oa.axial_inputs(drives=drives))
                .observation.select(plane="exit_grid", direction=1) for x in z]
    t = np.array([a.time_s[0] for a in arrivals])
    v = np.array([a.velocity_m_s[0, 2] for a in arrivals])
    assert sample_focus(z, t, v, weights=np.ones(3))[0].distance_m == pytest.approx(-.016, abs=1e-8)
    assert np.ptp(t+.01/v) > np.ptp(t)


def test_cutoff_and_clock():
    from msdesign.tracing.snapshots import Snapshots

    instrument, source = demonstration()
    long = trace_axial(source, stop_s=60e-6, **instrument.axial_inputs())
    check = trace_axial_reference(source, stop_s=60e-6, **instrument.axial_inputs())
    assert check.observation.method != long.observation.method
    for column in ("particle_id", "plane_index", "direction", "crossing"):
        np.testing.assert_array_equal(getattr(check.observation, column), getattr(long.observation, column))
    np.testing.assert_allclose(check.observation.time_s, long.observation.time_s, rtol=0, atol=1e-16)
    assert [t.zone for t in check.turns] == [t.zone for t in long.turns]
    mids = np.unique([(s.start_s+s.end_s)/2 for s in long.segments])
    frames = Snapshots.from_motion(long, mids, velocity_side="after")
    reference = Snapshots.from_motion(check, mids, velocity_side="after")
    np.testing.assert_allclose(frames.position_m, reference.position_m, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(frames.velocity_m_s, reference.velocity_m_s, atol=1e-8, rtol=0.)
    deviations = []
    for s in long.segments:
        i = np.searchsorted(mids, (s.start_s+s.end_s)/2)
        col, = np.flatnonzero(frames.particle_ids == s.particle_id)
        chord = (s.start.position_m[2]+s.end.position_m[2])/2
        deviations.append(abs(chord-frames.position_m[i, col, 2]))
    assert max(deviations) == pytest.approx(.01175, abs=1e-14, rel=0.)
    with pytest.raises(ValueError, match="(?i)tracer"):
        arrival_slope(instrument, source, tracer=trace_axial, stop_s=60e-6, base_trace=check, delta_z_m=1e-5)
    assert all(e.reason is StopReason.PLANE for e in long.observation.ends)
    from msdesign.compute.coaxial_oa_tof import pulse_intervals
    from msdesign.analysis.uncertainty import error_budget
    segments = pulse_intervals(long.observation, pulse=instrument.extraction_pulse)
    budget = error_budget(segments.duration_s, weights=segments.weights, coefficients=[1]*4)
    assert budget.sigma == pytest.approx(12.79274e-9, abs=1e-14)
    assert np.sqrt(sum(budget.variances)) > 30*budget.sigma
    short = trace_axial(source, stop_s=11e-6, **instrument.axial_inputs())
    assert all(e.reason is StopReason.DURATION for e in short.observation.ends)
    arrivals = short.observation.select(plane=("detector", "incident"), direction=-1)
    assert transmission(source, arrivals) == 0.
    with pytest.raises(ValueError, match="(?i)unknown"):
        final_transmission(source, arrivals)
    for segment in short.segments:
        full = next(s for s in long.segments if (s.particle_id,s.start_s)==(segment.particle_id,segment.start_s))
        assert full.state_at(segment.end_s) == segment.state_at(segment.end_s)
    delay = 50e-6
    shifted = coaxial_example(pulse_start_s=2e-6+delay, pulse_stop_s=12e-6+delay)
    assert shifted.drives.channels["oa", "exit_grid"] == instrument.drives.channels["oa", "exit_grid"] == StaticDrive(0)
    delayed = replace(source,time_s=source.time_s+delay)
    copy = trace_axial(delayed, stop_s=60e-6+delay, **shifted.axial_inputs())
    np.testing.assert_allclose(copy.observation.time_s-delay,long.observation.time_s,rtol=0,atol=1e-16)
    late_birth = trace_axial(replace(source,time_s=source.time_s+13e-6), stop_s=60e-6,
                             **instrument.axial_inputs())
    assert not len(late_birth.observation.select(plane=("detector", "incident"),direction=-1).time_s)
    first = [s for s in long.segments if s.particle_id == 1]
    assert first[0].end_s == 2e-6 and first[0].acceleration_m_s2 == 0.
    drive = PulseDrive(7.,2e-6,4e-6,3.)
    np.testing.assert_array_equal(drive.voltage_v([0.,2e-6,3e-6,4e-6,5e-6]), [3,10,10,3,3])


def test_slope_reuses_only_matching_baseline_and_reports_unobserved_ids():
    instrument, source = demonstration()
    stop = 33.3558e-6
    baseline = trace_axial(source, stop_s=stop, **instrument.axial_inputs())
    calls = []

    def counted(births, field, **conditions):
        calls.append(births)
        return trace_axial(births, field, **conditions)

    def slope(trace):
        return arrival_slope(instrument, source, tracer=counted, stop_s=stop,
                             delta_z_m=1e-5, base_trace=trace)

    other = coaxial_example(potentials_v=(100., 70., 70., 0.))
    with pytest.raises(ValueError, match="(?i)drives"):
        slope(trace_axial(source, stop_s=stop, **other.axial_inputs()))
    with pytest.raises(ValueError, match="(?i)cutoff"):
        slope(trace_axial(source, stop_s=60e-6, **instrument.axial_inputs()))
    with pytest.raises(ValueError, match="(?i)population"):
        slope(trace_axial(replace(source, time_s=source.time_s+1e-6), stop_s=stop, **instrument.axial_inputs()))
    with pytest.raises(ValueError, match="(?i)Insufficient observation coverage"):
        ends = tuple(replace(e, complete=False) for e in baseline.observation.ends)
        slope(replace(baseline, observation=replace(baseline.observation, ends=ends)))
    assert not calls
    result = slope(baseline)
    assert len(calls) == 4
    assert source.role == "population" and all(arm.role == "reference" for arm in calls)
    assert result["unobserved_ids_per_run"] == [[1], [1], [], [1], []]
    assert result["stable_ids"] == [2, 3]
    assert result == slope(None)
    assert len(calls) == 9
    change = arrival_slope(instrument, source, tracer=trace_axial, stop_s=60e-6, delta_vz_m_s=.1)
    assert change["changed_branch_ids"] == [1, 2, 3] and change["fine"] == {}


def test_retune_per_geometry_keeps_incomplete_search_out_of_final_comparison():
    from msdesign.compute.coaxial_oa_tof import focus_scan
    from research.oa_time_focus.run import grid_setting

    _, source = demonstration()
    options = dict(instrument_at=grid_setting, tracer=trace_axial,
                   drifts_m=[.1, .105, .1], start_v=30, bounds_v=[10, 70],
                   step_v=10, resolution_v=.625, stop_s=60e-6)
    rows, choice = focus_scan(source, limit=30, **options)
    assert choice.front == (1,) and rows[0].result is rows[2].result
    from msdesign.execution.local import Local
    from msdesign.execution.resources import Resources
    with Local(workers=2, probe=True, each=Resources(1, 256 << 20, 256 << 20),
               available=lambda: Resources(2, 2**30, 2**30)) as local:
        parallel, chosen = focus_scan(source, limit=30, dispatch=local.run, **options)
        assert [r.result for r in parallel] == [r.result for r in rows]
        assert chosen.front == choice.front and parallel[0].result is parallel[2].result
        assert local.progress().submitted == 2
    for row, expected in zip(rows[:2], (39.375, 19.375)):
        observed = row.result.measurements
        assert min(observed, key=lambda p: observed[p].values) == (expected,)
        instrument, _ = demonstration(drift_m=row.effective, potentials_v=(100., 70., expected, 0.))
        events = trace_axial_reference(source, stop_s=60e-6, **instrument.axial_inputs()).observation
        time = events.select(plane=("detector", "incident"), direction=-1, crossing=1).time_s
        assert observed[(expected,)].values[0] == pytest.approx(np.ptp(time), abs=1e-12)
    rows, choice = focus_scan(source, limit=1, **options)
    assert not choice.front and choice.pending == (0, 1, 2)


def test_historical_membership():
    case = historical()
    pulse = case.extraction_pulse
    assert pulse.start_s == pytest.approx(80.0513730009902e-6, abs=1e-18)
    assert pulse.stop_s-pulse.start_s == pytest.approx(7.2727272727272725e-6, abs=1e-18)
    assert case.design.tube.length_m == pytest.approx(.9430854868034111)
    assert case.design.layout.containing((.058,0.,-.0005)) == (("oa","shield_wall"),("detector","plate"))
    with pytest.raises(ValueError, match="plane drives"):
        case.axial_inputs()


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
@pytest.mark.parametrize("birth", [0., 80e-6])
def test_clock_origin_preserves_near_critical_events(birth, tracer):
    q_m = ion(100., 1).charge_to_mass_c_kg
    mirror = GriddedMirror(stages_m=(.05, .05))
    for energy, reason in ((200.-1e-8, StopReason.DOMAIN_EXIT),
                           (200., StopReason.CONTACT),
                           (200.+1e-8, StopReason.CONTACT)):
        source = release(-.1, np.sqrt(2*energy*q_m), t=birth)
        flight = tracer(source, stop_s=birth+100e-6,
                        **mirror.axial_inputs(upstream_m=.1, drives=mirror.static_drives((0., 100., 200.))))
        assert flight.observation.ends[0].reason is reason
    mirror = GriddedMirror(stages_m=(.08,))
    close_planes = tuple(ObservationPlane.axial(name, .01+offset) for name, offset in
                         (("below", -1e-13), ("touch", 0.), ("above", 1e-13)))
    source = release(-.1, np.sqrt(40*q_m), t=birth)
    obs = tracer(source, mirror.field(mirror.static_drives((0., 160.)), upstream_m=.1), planes=close_planes, stop_s=birth+100e-6).observation
    assert obs.plane_index.tolist() == [0, 0]
    assert obs.direction.tolist() == [1, -1]


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_multi_pass_stops_only_on_requested_occurrence(tracer):
    source = release(-.0005, 1000., t=7e-6)
    field = AxialField([-.002, -.001, .001, .002], [2000., 0., -2000.])
    gate = ObservationPlane.axial("again", 0., "arbitrary")
    trace = tracer(source, field, planes=(gate,), duration_s=40e-6, stop_on=(gate.key, 1, 3))
    obs = trace.observation
    assert obs.direction.tolist() == [1, -1, 1, -1, 1]
    assert obs.crossing.tolist() == [1, 1, 2, 2, 3]
    assert [turn.zone for turn in trace.turns] == [2, 0, 2, 0]
    assert obs.ends[0].reason == "plane" and obs.ends[0].status == "active"
    period = 4e-6 + 4*1000/(2000*source.species.charge_to_mass_c_kg)
    assert obs.ends[0].stop_s == pytest.approx(7.5e-6+2*period, abs=1e-16)
    with pytest.raises(ValueError, match="(?i)stop crossing"):
        tracer(source, field, planes=(gate,), duration_s=1e-6, stop_on=(gate, 1, 0))


@pytest.mark.parametrize("tracer", [trace_axial, trace_axial_reference])
def test_stopping_at_a_switch_is_not_necessarily_a_turn(tracer):
    a = 1000.*ion(100, 1).charge_to_mass_c_kg
    source = release(-.5*a*1e-12, a*1e-6)
    target = ObservationPlane.axial("zero", 0.)
    for after in (-20., 0., 20.):
        brake = PulseDrive(-20.-after, 0., 1e-6, after)
        field = AxialVoltages([-.01, .01], (brake, StaticDrive(0)))
        flight = tracer(source, field, planes=(target,), stop_s=2e-6)
        assert not flight.observation.time_s.size
        assert len(flight.turns) == int(after < 0)
        assert flight.segments[0].end.velocity_m_s[2] == 0.
        assert flight.observation.ends[0].last.velocity_m_s[2] == pytest.approx(a*1e-6*after/20)


def test_named_end_electrodes_are_independent_of_observations(tmp_path):
    from msdesign.store.codecs.observations import read_observations, write_observations

    field = AxialField([0., .01], [0.])
    plate = ObservationPlane.axial("arbitrary", 0., "left", radius_m=.001)
    source = release(.005, -1000.)
    flight = trace_axial(source, field, end_electrodes=(plate,), stop_s=10e-6)
    assert not flight.observation.planes
    end, = flight.observation.ends
    assert end.boundary.target == plate.key and end.loss is None
    write_observations(tmp_path/"contact", source, flight.observation)
    assert read_observations(tmp_path/"contact")[1].ends == (end,)
    outside = release(.005, -1000., x=.002)
    miss = trace_axial(outside, field, end_electrodes=(plate,), stop_s=10e-6)
    assert miss.observation.ends[0].boundary.target == ("axial", "z-")
    with pytest.raises(ValueError, match="(?i)field"):
        trace_axial(release(-.001, 1000.), field, stop_s=1e-6)


@pytest.mark.parametrize(("duration_us", "expected"), [(5, 0.), (10, 1.), (15, 1.)])
def test_cutoff_agrees_across_techniques(tmp_path, duration_us, expected):
    (tmp_path/"fly_started").write_bytes(b"started\n")
    (tmp_path/"fly_completed").write_bytes(b"completed\n")
    (tmp_path/"trajectory.jsonl").write_text(
        '["kind","ion","tof_us","x_mm","y_mm","z_mm","vx_mm_us","vy_mm_us","vz_mm_us","instance","splat"]\n'
        '["birth",1,0,0,0,0,0,0,1,1,0]\n'
        f'["duration",1,{duration_us},0,0,{duration_us},0,0,1,1,0]\n',
        encoding="ascii",
    )
    source = release(0., 1000., t=80e-6)
    (tmp_path/"config.lua").write_text(birth_binding(source) + "\nreturn {}\n")
    field = AxialField([0., .02], [0.])
    plane = ObservationPlane.axial("exit", .01)
    stop_s = 80e-6+duration_us*1e-6
    observations = (
        trace_axial(source, field, planes=(plane,), stop_s=stop_s).observation,
        trace_axial_reference(source, field, planes=(plane,), stop_s=stop_s).observation,
        read_flight(tmp_path, source, (plane,)),
    )
    for obs in observations:
        selected = obs.select(plane="exit", direction=1)
        assert transmission(source, selected) == expected
        if expected:
            assert final_transmission(source, selected) == 1.
        else:
            with pytest.raises(ValueError, match="(?i)unknown"):
                final_transmission(source, selected)
        missing = replace(selected, ends=(replace(selected.ends[0], complete=False),))
        with pytest.raises(ValueError, match="(?i)Insufficient observation coverage"):
            transmission(source, missing)


def test_first_zone_selection_ignores_outside_particles_and_replays_original_births():
    from msdesign.compute.replay import ReplayPass, ReplayBasis, replay
    from msdesign.fields.timing import Action, Control
    from msdesign.tracing.motion import PrefixCheck
    from msdesign.tracing.snapshots import Snapshots

    instrument, source = demonstration()
    oa = instrument.design.accelerator
    # At t=3 the same two eligible particles are closer, but the third is very far away.
    positions = np.zeros((2, 3, 3))
    positions[:, :, 2] = .0025
    positions[:, :, 0] = [[-.002, .002, .006], [-.001, .001, 1.]]
    grid = Snapshots(source, [2e-6, 3e-6], source.particle_id, positions)
    assert oa.extraction_trigger(grid, window_s=(2e-6, 3e-6)).observed_s == 3e-6
    positions[1, 2] = np.nan
    with pytest.raises(ValueError, match="(?i)incomplete extraction"):
        oa.extraction_trigger(replace(grid, position_m=positions), window_s=(2e-6, 3e-6))

    basis = ReplayBasis("lab-v1", "coaxial-v1", "ideal-axial-v1", None)
    times = (2e-6, 3e-6)
    births = source.particle_id
    keys = [(pid, 1.5e-6) for pid in births]

    def trace(source, *, controls):
        off = dict.fromkeys(oa.inputs, 0.)
        drives = dict.fromkeys(off, StaticDrive(0))
        if controls:
            t = controls[0].actions[0].effective_s
            on = {k: instrument.drives.voltages_v(3e-6)["oa", k] for k in off}
            drives = oa.pulse(on, off, start_s=t, stop_s=t+10e-6)
        table = instrument.drives.updated({("oa", k): v for k, v in drives.items()})
        result = trace_axial(source, stop_s=60e-6, **replace(instrument, drives=table).axial_inputs())

        def state(pid, t):
            return next(s.state_at(t) for s in result.segments if s.particle_id == pid and s.start_s <= t <= s.end_s)

        points = None
        if not controls:
            p = [[state(pid, t).position_m for pid in births] for t in times]
            points = Snapshots(source, times, births, p)
        return ReplayPass(source, basis, controls, [(pid, state(pid, t)) for pid, t in keys], points, result.observation)

    first = trace(source, controls=())
    trigger = oa.extraction_trigger(first.snapshots, window_s=times)
    t = trigger.observed_s
    assert (t, trigger.available_s) == times and trigger.kind == "retrospective"
    control = Control(trigger, (Action(("oa", "extract"), t, t),))
    formal = replay(trace, first, control, basis=basis, check=PrefixCheck(source, keys, 0., 0.))
    arrival = formal.observation.select(plane=("detector", "incident"), direction=-1)
    assert set(arrival.particle_id) == set(births)
    expected = trace_axial(source, stop_s=60e-6, **instrument.axial_inputs()).observation
    np.testing.assert_array_equal(formal.observation.time_s, expected.time_s)


def test_extraction_selects_and_normalizes_in_the_physical_aperture():
    from msdesign.tracing.snapshots import Snapshots
    from research.oa_time_focus.run import run_case

    instrument, source = demonstration()
    shift = (.005, -.001)
    _, moved, flight, _ = run_case(center_m=shift, delta_z_m=None)
    np.testing.assert_allclose(moved.position_m, source.position_m + [*shift, 0.])
    arrivals = flight.observation.select(plane=("detector", "incident"), direction=-1)
    np.testing.assert_array_equal(arrivals.particle_id, source.particle_id)
    assert demonstration(center_m=shift, source=source)[1] is source
    oa = instrument.design.accelerator
    times = (2e-6, 3e-6)
    positions = np.full((2, 3, 3), [.0035, .0025, .0025])
    corner = Snapshots(source, times, source.particle_id, positions)
    assert oa.extraction_trigger(corner, window_s=times) is not None
    for dimensions, boundary in [((.008,), dict(radius_m=.004)), ((.008, .004), dict(half_widths_m=(.004, .002)))]:
        variant = replace(oa, aperture_size_m=dimensions)
        assert variant.planes == axial_accelerator(edges_m=oa.edges_m, **boundary).planes
        assert variant.extraction_trigger(corner, window_s=times) is None

    # Along the 8 mm side, 2 mm is better centered than 1.5 mm along the 4 mm side.
    slot = axial_accelerator(edges_m=oa.edges_m, half_widths_m=(.004, .002))
    rotated = replace(slot, planes=tuple(replace(p, width_axis=(0., 1., 0.)) for p in slot.planes))
    positions[0, :, :2], positions[1, :, :2] = (0., .002), (.0015, 0.)
    assert rotated.extraction_trigger(replace(corner, position_m=positions), window_s=times).observed_s == times[0]


def test_arbitrary_axial_boundaries_and_dividers_have_one_source_of_voltage():
    for n in (1, 2, 4, 7):
        edges = np.linspace(0, .02, n+1)
        oa = axial_accelerator(edges_m=edges)
        on = dict(zip((p.name for p in oa.planes), np.linspace(100., 0., n+1), strict=True))
        drives = oa.pulse(on, dict.fromkeys(on, 0), start_s=0., stop_s=1e-4)
        shot = trace_axial(release(.001, 0.), stop_s=1e-5, **oa.axial_inputs(drives=drives))
        exit = shot.observation.select(plane="exit_grid", direction=1)
        assert exit.velocity_m_s[0, 2]**2 == pytest.approx(2*95*ion(100., 1).charge_to_mass_c_kg)
        with pytest.raises(ValueError, match="finite aperture"):
            _ = oa.ideal_grids
        assert len(axial_accelerator(edges_m=edges, half_width_m=.004).ideal_grids) == n
        with pytest.raises(ValueError, match="every independent input"):
            oa.pulse({}, {"repeller": 0.}, start_s=0., stop_s=1e-4)
    mirror = GriddedMirror(stages_m=(.05,)*3, ring_counts=(2, 3, 1),
                        bore_radius_m=.01, ring_radius_m=.02, ring_thickness_m=.001)
    fixed = mirror.wiring("m")
    assert len(fixed.inputs) == 4 and len(mirror.ideal_grids) == 3
    table = fixed.bind({("m", name): StaticDrive(v)
                        for name, v in zip(mirror.endpoints, (0., 90., 130., 200.), strict=True)})
    assert table.voltages_v(0)["m", "stage2_ring_1"] == 100
    assert table.voltages_v(0)["m", "stage3_ring_1"] == 165
    field = mirror.field(mirror.static_drives((0., 90., 130., 200.)))
    assert [field.ez_at(i, 0.) for i in range(3)] == pytest.approx([-1800, -800, -1400])
